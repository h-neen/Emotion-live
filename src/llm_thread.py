"""
src/llm_thread.py
==================
LLM pipeline: SharedState → Ollama (Mistral 7B Q4) → Kokoro TTS → Speaker

Flow:
  1. Polls SharedState for a new transcript (audio thread writes it).
  2. Takes a snapshot of current emotion + history.
  3. Builds a system prompt that embeds the emotion context.
  4. Streams tokens from Ollama's /api/chat endpoint.
  5. Passes each sentence chunk to Kokoro TTS for low-latency playback.
  6. Monitors interrupt_requested; stops generation + TTS mid-stream if triggered.

VRAM budget:
  Mistral 7B Q4_K_M  ≈ 4.2 GB
  Whisper tiny.en    ≈ 0.2 GB
  EA-Net dual-backbone ≈ 1.0 GB
  Total              ≈ 5.4 GB  ✓ fits in 6GB with headroom
"""

import logging
import re
import threading
import time
from typing import Generator, Optional

import requests

from shared_state import EMOTION_TONE, SharedState

logger = logging.getLogger(__name__)


# ─── Sentence splitter for TTS chunking ──────────────────────────────────────

_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')

def split_into_sentences(text: str) -> list[str]:
    """Split streamed text into sentence chunks for TTS pipelining."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


# ─── Kokoro TTS wrapper ───────────────────────────────────────────────────────

class KokoroTTS:
    """
    Thin wrapper around the kokoro Python package.
    Install: pip install kokoro sounddevice
    Download voice models: python -c "from kokoro import KPipeline; KPipeline('a')"
    """

    def __init__(self, voice: str = "af_bella", speed: float = 1.1):
        self.voice = voice
        self.speed = speed
        self._pipeline = None
        self._stop_event = threading.Event()
        self._load()

    def _load(self):
        try:
            from kokoro import KPipeline
            # lang_code: 'a' = American English, 'b' = British English
            self._pipeline = KPipeline(lang_code="a")
            logger.info(f"[TTS] Kokoro loaded. Voice: {self.voice}")
        except ImportError:
            logger.warning("[TTS] kokoro not installed. TTS will print text only.")
        except Exception as e:
            logger.error(f"[TTS] Failed to load Kokoro: {e}")

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def speak(self, text: str, state: SharedState):
        """
        Synthesise and play audio for `text`.
        Monitors stop_event; aborts playback if set.
        """
        if not text.strip():
            return

        self._stop_event.clear()

        if self._pipeline is None:
            # Fallback: print text if Kokoro not available
            print(f"\n[EMOTIVE]: {text}\n")
            return

        try:
            import sounddevice as sd

            with state.lock:
                state.tts_is_playing = True

            generator = self._pipeline(text, voice=self.voice, speed=self.speed)
            for _, _, audio in generator:
                if self._stop_event.is_set() or state.is_shutting_down:
                    logger.info("[TTS] Playback interrupted.")
                    break
                sd.play(audio, samplerate=24000)
                sd.wait()

        except Exception as e:
            logger.error(f"[TTS] Playback error: {e}")
            print(f"\n[EMOTIVE]: {text}\n")
        finally:
            with state.lock:
                state.tts_is_playing = False
            state.clear_interrupt()


# ─── Ollama streaming client ──────────────────────────────────────────────────

def stream_ollama(
    model: str,
    messages: list[dict],
    base_url: str,
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama /api/chat.
    Yields one text chunk per token.
    """
    import json

    url = f"{base_url}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    with requests.post(url, json=payload, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            delta = chunk.get("message", {}).get("content", "")
            if delta:
                yield delta
            if chunk.get("done", False):
                break


# ─── LLM Thread ───────────────────────────────────────────────────────────────

class LLMThread(threading.Thread):
    """
    Polls SharedState for new user input, injects emotion context into the
    system prompt, streams Mistral response, and pipes it to Kokoro TTS.
    """

    def __init__(self, state: SharedState, cfg: dict, tts_cfg: dict):
        super().__init__(name="LLMThread", daemon=True)
        self.state = state
        self.cfg = cfg
        self.tts = KokoroTTS(
            voice=tts_cfg.get("voice", "af_bella"),
            speed=tts_cfg.get("speed", 1.1),
        )
        self._last_transcript: str = ""

    def _build_system_prompt(self, emotion: str, confidence: float) -> str:
        template = self.cfg.get("system_prompt_template", "")
        tone = EMOTION_TONE.get(emotion, "natural and conversational")
        return template.format(emotion=emotion, confidence=confidence) + \
               f"\nConversational tone: {tone}."

    def _build_messages(self, snap: dict) -> list[dict]:
        system_msg = {
            "role": "system",
            "content": self._build_system_prompt(snap["emotion"], snap["confidence"]),
        }
        history = snap["history"]
        # Always include the latest user message last
        user_msg = {"role": "user", "content": snap["transcript"]}
        return [system_msg] + history + [user_msg]

    def run(self):
        model    = self.cfg.get("model", "mistral:7b-instruct-q4_K_M")
        base_url = self.cfg.get("base_url", "http://localhost:11434")
        temp     = self.cfg.get("temperature", 0.7)
        max_tok  = self.cfg.get("max_tokens", 512)

        # Register the TTS stop event with the audio thread (set by interruption)
        logger.info("[LLM] Thread started. Waiting for user input...")

        while not self.state.is_shutting_down:
            time.sleep(0.05)  # 50ms poll interval

            snap = self.state.snapshot()
            transcript = snap["transcript"]

            # Skip if no new transcript
            if not transcript or transcript == self._last_transcript:
                continue

            # Skip if TTS or LLM is already running (shouldn't race, but guard)
            if self.state.llm_is_generating:
                continue

            self._last_transcript = transcript
            logger.info(f"[LLM] User: '{transcript}' | Emotion: {snap['emotion']} ({snap['confidence']:.0%})")

            # ── Push user turn to history ─────────────────────────────────
            self.state.push_history("user", transcript)

            # ── Build messages with live emotion ──────────────────────────
            messages = self._build_messages(snap)

            # ── Stream from Ollama ────────────────────────────────────────
            with self.state.lock:
                self.state.llm_is_generating = True

            full_response = ""
            sentence_buffer = ""
            self.tts.stop_event.clear()

            try:
                for token in stream_ollama(model, messages, base_url, temp, max_tok):
                    # Check for user interruption mid-generation
                    if self.state.interrupt_requested or self.state.is_shutting_down:
                        logger.info("[LLM] Generation interrupted by user.")
                        self.tts.stop_event.set()
                        break

                    full_response += token
                    sentence_buffer += token
                    print(token, end="", flush=True)  # Console streaming

                    # ── TTS pipelining: speak sentence-by-sentence ─────────
                    sentences = split_into_sentences(sentence_buffer)
                    if len(sentences) > 1:
                        # Speak all complete sentences, keep last partial
                        for s in sentences[:-1]:
                            if s and not self.state.interrupt_requested:
                                self.tts.speak(s, self.state)
                        sentence_buffer = sentences[-1]

                # Speak any remaining partial sentence
                if sentence_buffer.strip() and not self.state.interrupt_requested:
                    self.tts.speak(sentence_buffer.strip(), self.state)

                print()  # Newline after streaming

            except requests.exceptions.ConnectionError:
                logger.error("[LLM] Cannot connect to Ollama. Is it running? Run: ollama serve")
                full_response = "Sorry, I couldn't connect to the language model."
                self.tts.speak(full_response, self.state)
            except Exception as e:
                logger.error(f"[LLM] Unexpected error: {e}")
            finally:
                with self.state.lock:
                    self.state.llm_is_generating = False

            if full_response:
                self.state.push_history("assistant", full_response)
                logger.info(f"[LLM] Response complete ({len(full_response)} chars).")

        logger.info("[LLM] Thread stopped.")
