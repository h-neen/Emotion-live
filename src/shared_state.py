"""
src/shared_state.py
====================
Thread-safe central state object shared by Vision, Audio, and LLM threads.

Design principle:
  All writes are protected by a single threading.Lock.
  Reads are unprotected (they are fast and atomic for Python primitives).
  The LLM thread copies state before a long generation to avoid blocking.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ─── Emotion label set (FER2013 / EA-Net order) ───────────────────────────────
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Behavioral tone map — injected into LLM system prompt
EMOTION_TONE = {
    "Angry":    "calm, measured, de-escalating",
    "Disgust":  "calm and non-judgmental",
    "Fear":     "reassuring and gentle",
    "Happy":    "enthusiastic and warm",
    "Sad":      "supportive and empathetic",
    "Surprise": "engaged and curious",
    "Neutral":  "natural and conversational",
}


@dataclass
class SharedState:
    """
    Single source of truth for all inter-thread data.

    Thread safety contract:
      - Use `with state.lock:` before ANY write.
      - Reads outside the lock are fine for display/logging (stale-tolerant).
      - Call `state.update_emotion()` and `state.update_transcript()` helpers
        which handle locking internally.
    """

    # ── Vision data ─────────────────────────────────────────────────────────
    current_emotion: str = "Neutral"
    emotion_confidence: float = 0.0
    # Raw per-class probabilities from last EA-Net forward pass
    emotion_probs: list = field(default_factory=lambda: [0.0] * 7)
    # Sliding window for smoothing (stores last N emotion labels)
    _emotion_history: deque = field(default_factory=lambda: deque(maxlen=5))
    face_detected: bool = False
    last_vision_ts: float = field(default_factory=time.time)

    # ── Audio / STT data ─────────────────────────────────────────────────────
    transcript: str = ""              # Full utterance from Whisper
    is_speaking: bool = False         # VAD currently detecting voice
    interrupt_requested: bool = False # User started speaking mid-TTS
    last_audio_ts: float = field(default_factory=time.time)

    # ── LLM / TTS state ──────────────────────────────────────────────────────
    llm_is_generating: bool = False
    tts_is_playing: bool = False
    conversation_history: list = field(default_factory=list)  # [{role, content}]

    # ── System control ────────────────────────────────────────────────────────
    shutdown_event: threading.Event = field(default_factory=threading.Event)

    # ── Internal lock (not serialised; created post-init) ─────────────────────
    lock: threading.Lock = field(default_factory=threading.Lock)

    # ─────────────────────────────────────────────────────────────────────────
    # Convenience write helpers (all lock internally)
    # ─────────────────────────────────────────────────────────────────────────

    def update_emotion(self, label: str, confidence: float, probs: list,
                       smoothing_frames: int = 5) -> bool:
        """
        Write new emotion from Vision thread.
        Applies a rolling-mode smoother over `smoothing_frames` to reduce jitter.
        Returns True if the dominant emotion changed.
        """
        with self.lock:
            self._emotion_history.append(label)
            # Rolling mode: most frequent label in window
            from collections import Counter
            smoothed = Counter(self._emotion_history).most_common(1)[0][0]
            changed = smoothed != self.current_emotion
            self.current_emotion = smoothed
            self.emotion_confidence = confidence
            self.emotion_probs = probs
            self.face_detected = True
            self.last_vision_ts = time.time()
            return changed

    def mark_no_face(self):
        with self.lock:
            self.face_detected = False
            self.current_emotion = "Neutral"
            self.emotion_confidence = 0.0

    def update_transcript(self, text: str):
        """Write completed utterance from Audio thread."""
        with self.lock:
            self.transcript = text.strip()
            self.last_audio_ts = time.time()

    def set_speaking(self, speaking: bool):
        with self.lock:
            self.is_speaking = speaking
            if speaking and self.tts_is_playing:
                self.interrupt_requested = True

    def clear_interrupt(self):
        with self.lock:
            self.interrupt_requested = False

    def push_history(self, role: str, content: str):
        """Append a turn to the conversation history for the LLM."""
        with self.lock:
            self.conversation_history.append({"role": role, "content": content})
            # Keep last 20 turns to stay within context window
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]

    def snapshot(self) -> dict:
        """
        Return a lock-protected copy of all LLM-relevant state.
        Use this in the LLM thread so it doesn't hold the lock during generation.
        """
        with self.lock:
            return {
                "emotion": self.current_emotion,
                "confidence": self.emotion_confidence,
                "transcript": self.transcript,
                "history": list(self.conversation_history),
                "face_detected": self.face_detected,
            }

    def request_shutdown(self):
        self.shutdown_event.set()

    @property
    def is_shutting_down(self) -> bool:
        return self.shutdown_event.is_set()
