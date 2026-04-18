"""
src/main.py
============
Emotive-Live — Main entry point.

Starts three daemon threads in order:
  1. VisionThread  — webcam + EA-Net inference (GPU)
  2. AudioThread   — VAD + Faster-Whisper STT (GPU, lightweight)
  3. LLMThread     — Mistral 7B + Kokoro TTS (GPU, heavy)

All threads share a single SharedState instance and communicate
exclusively through it. The main thread blocks until shutdown.

Usage:
  python src/main.py                          # uses configs/config.yaml
  python src/main.py --config my_config.yaml  # custom config
  python src/main.py --no-vision              # text-only mode (keyboard input)
  python src/main.py --no-tts                 # LLM output to console only
"""

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

import yaml

# ── Ensure src/ is importable regardless of cwd ──────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_state import SharedState
from vision_thread import VisionThread
from audio_thread  import AudioThread
from llm_thread    import LLMThread


# ─── Logging setup ───────────────────────────────────────────────────────────

def setup_logging(level: str, log_file: str):
    fmt = "%(asctime)s [%(threadName)s] %(levelname)s — %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format=fmt, handlers=handlers)


# ─── Config loader ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── Keyboard input mode (--no-vision + text mode) ───────────────────────────

def keyboard_input_thread(state: SharedState):
    """Fallback: type messages into the terminal instead of speaking."""
    import threading

    def _loop():
        print("\n[Emotive-Live] Text mode active. Type your message and press Enter.")
        while not state.is_shutting_down:
            try:
                text = input("You: ").strip()
                if text:
                    state.update_transcript(text)
            except (EOFError, KeyboardInterrupt):
                state.request_shutdown()
                break

    t = threading.Thread(target=_loop, name="KeyboardInput", daemon=True)
    t.start()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Emotive-Live — Local Multimodal AI")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--no-vision", action="store_true",
                        help="Disable webcam/emotion detection (text mode)")
    parser.add_argument("--no-tts", action="store_true",
                        help="Disable TTS output (print only)")
    parser.add_argument("--no-audio", action="store_true",
                        help="Disable microphone (use keyboard input)")
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)
    cfg = load_config(str(config_path))

    # ── Logging ──────────────────────────────────────────────────────────────
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level    = log_cfg.get("level", "INFO"),
        log_file = log_cfg.get("log_file", "logs/emotive_live.log"),
    )
    logger = logging.getLogger("main")
    logger.info("=" * 60)
    logger.info("  Emotive-Live starting up")
    logger.info("=" * 60)

    # ── Print VRAM budget estimate ────────────────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {total_vram:.1f} GB")
    except Exception:
        pass

    # ── Shared state ─────────────────────────────────────────────────────────
    state = SharedState()

    # ── Register shutdown signals ─────────────────────────────────────────────
    def handle_shutdown(sig, frame):
        logger.info("Shutdown signal received. Stopping...")
        state.request_shutdown()

    signal.signal(signal.SIGINT,  handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    threads = []

    # ── Vision thread ─────────────────────────────────────────────────────────
    if not args.no_vision:
        vision_cfg = cfg.get("vision", {})
        vision_cfg["show_webcam_overlay"] = cfg.get("logging", {}).get(
            "show_webcam_overlay", True
        )
        vt = VisionThread(state, vision_cfg)
        vt.start()
        threads.append(vt)
        logger.info("Vision thread started.")
    else:
        logger.info("Vision disabled — emotions fixed at Neutral.")

    # ── Audio thread ──────────────────────────────────────────────────────────
    if not args.no_audio:
        audio_cfg = cfg.get("audio", {})
        at = AudioThread(state, audio_cfg)
        at.start()
        threads.append(at)
        logger.info("Audio thread started.")
    else:
        keyboard_input_thread(state)
        logger.info("Keyboard input mode active.")

    # Give audio + vision a moment to initialise before LLM loads
    time.sleep(1.5)

    # ── LLM + TTS thread ──────────────────────────────────────────────────────
    llm_cfg = cfg.get("llm", {})
    tts_cfg = cfg.get("tts", {})
    if args.no_tts:
        tts_cfg["voice"] = None  # LLMThread will print only
    lt = LLMThread(state, llm_cfg, tts_cfg)
    lt.start()
    threads.append(lt)
    logger.info("LLM thread started.")

    # Register TTS stop event with audio thread (for interruption)
    if not args.no_audio and at.is_alive():
        at.set_stop_tts_event(lt.tts.stop_event)

    logger.info("All threads running. Press Q in the camera window or Ctrl+C to quit.")

    # ── Main loop — wait for shutdown ─────────────────────────────────────────
    while not state.is_shutting_down:
        time.sleep(0.2)
        # Check if vision thread died (user pressed Q in OpenCV window)
        if not args.no_vision and not vt.is_alive():
            state.request_shutdown()

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    logger.info("Waiting for threads to finish...")
    for t in threads:
        t.join(timeout=5.0)
        if t.is_alive():
            logger.warning(f"Thread {t.name} did not stop cleanly.")

    logger.info("Emotive-Live stopped. Goodbye.")


if __name__ == "__main__":
    main()
