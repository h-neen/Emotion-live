"""
src/audio_thread.py
====================
Audio pipeline: Microphone → Silero VAD → Faster-Whisper → SharedState

Design:
  1. PyAudio captures 16kHz mono audio in small chunks (30ms).
  2. Silero VAD (or WebRTC VAD as fallback) gates which chunks contain speech.
  3. Speech chunks are accumulated until a silence gap triggers STT.
  4. Faster-Whisper (tiny.en, int8) transcribes the buffer.
  5. Transcript written to SharedState; LLM thread picks it up.
  6. If TTS is playing and VAD detects voice, interrupt_requested is set.

VRAM impact: Whisper tiny.en in int8 ≈ 200MB — safe on 6GB.
"""

import logging
import queue
import threading
import time
from typing import Optional

import numpy as np

from shared_state import SharedState

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_MS    = 30                               # VAD processes 30ms frames
CHUNK_SIZE  = int(SAMPLE_RATE * CHUNK_MS / 1000)   # 480 samples


# ─── Silero VAD loader ────────────────────────────────────────────────────────

def load_silero_vad():
    """Load Silero VAD from torchhub (cached after first download ~5MB)."""
    import torch
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
        verbose=False,
    )
    get_speech_ts = utils[0]
    return model, get_speech_ts


# ─── Audio Thread ─────────────────────────────────────────────────────────────

class AudioThread(threading.Thread):
    """
    Captures microphone audio, applies VAD, and transcribes with Faster-Whisper.
    """

    def __init__(self, state: SharedState, cfg: dict):
        super().__init__(name="AudioThread", daemon=True)
        self.state = state
        self.cfg = cfg
        self._audio_queue: queue.Queue = queue.Queue()
        self._stop_tts_event: Optional[threading.Event] = None

    def set_stop_tts_event(self, event: threading.Event):
        """Register the TTS stop event so this thread can trigger interruptions."""
        self._stop_tts_event = event

    def _load_whisper(self):
        from faster_whisper import WhisperModel
        model_size = self.cfg.get("whisper_model", "tiny.en")
        compute   = self.cfg.get("whisper_compute_type", "int8")
        device    = self.cfg.get("whisper_device", "cuda")
        logger.info(f"[Audio] Loading Faster-Whisper ({model_size}, {compute}) ...")
        model = WhisperModel(model_size, device=device, compute_type=compute)
        logger.info("[Audio] Whisper loaded.")
        return model

    def _mic_callback(self, in_data, frame_count, time_info, status):
        """PyAudio stream callback — puts raw bytes into queue."""
        self._audio_queue.put(in_data)
        return (None, 0)  # paContinue

    def run(self):
        import pyaudio
        import torch

        whisper = self._load_whisper()
        vad_model, _ = load_silero_vad()

        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=self._mic_callback,
        )
        stream.start_stream()
        logger.info("[Audio] Microphone open. Listening...")

        speech_buffer: list[np.ndarray] = []
        is_in_speech = False
        silence_start: Optional[float] = None
        min_speech_s  = self.cfg.get("min_speech_duration", 0.6)
        silence_dur_s = self.cfg.get("silence_duration", 1.0)

        while not self.state.is_shutting_down:
            try:
                raw = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Convert bytes → float32 in [-1, 1]
            audio_np = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Convert to tensor and add the batch dimension [1, N]
            tensor = torch.from_numpy(audio_np).unsqueeze(0)
            
            # Silero VAD requires chunks of at least 512 samples. 
            # PyAudio might return slightly fewer depending on buffer timing.
            if tensor.shape[1] < 512:
                pad_len = 512 - tensor.shape[1]
                tensor = torch.nn.functional.pad(tensor, (0, pad_len))

            # ── Silero VAD ────────────────────────────────────────────────
            with torch.no_grad():
                try:
                    speech_prob = vad_model(tensor, SAMPLE_RATE).item()
                except Exception as e:
                    logger.warning(f"VAD error: {e}")
                    speech_prob = 0.0

            voice_active = speech_prob > 0.5

            if voice_active:
                # Interrupt TTS if it was playing
                if self.state.tts_is_playing:
                    logger.info("[Audio] Interruption detected — stopping TTS.")
                    self.state.set_speaking(True)
                    if self._stop_tts_event:
                        self._stop_tts_event.set()
                else:
                    self.state.set_speaking(True)

                if not is_in_speech:
                    logger.debug("[Audio] Speech start detected.")
                    is_in_speech = True
                    silence_start = None

                speech_buffer.append(audio_np)

            else:
                if is_in_speech:
                    if silence_start is None:
                        silence_start = time.time()
                    elif (time.time() - silence_start) >= silence_dur_s:
                        # ── End of utterance — run Whisper ────────────────
                        total_s = len(speech_buffer) * CHUNK_MS / 1000.0
                        if total_s >= min_speech_s:
                            self._transcribe(whisper, speech_buffer)
                        else:
                            logger.debug(f"[Audio] Utterance too short ({total_s:.2f}s), skipping.")

                        speech_buffer.clear()
                        is_in_speech = False
                        silence_start = None
                        self.state.set_speaking(False)

        stream.stop_stream()
        stream.close()
        pa.terminate()
        logger.info("[Audio] Thread stopped.")

    def _transcribe(self, whisper, chunks: list[np.ndarray]):
        """Concatenate speech chunks and run Faster-Whisper."""
        audio = np.concatenate(chunks)
        logger.info(f"[Audio] Transcribing {len(audio)/SAMPLE_RATE:.1f}s of audio...")
        t0 = time.time()
        segments, info = whisper.transcribe(
            audio,
            beam_size=1,            # Greedy for low latency
            language="en",
            vad_filter=True,        # Whisper's built-in VAD as second pass
            vad_parameters={"min_silence_duration_ms": 300},
        )
        text = " ".join(seg.text for seg in segments).strip()
        elapsed = time.time() - t0
        logger.info(f"[Audio] STT result ({elapsed:.2f}s): '{text}'")
        if text:
            self.state.update_transcript(text)