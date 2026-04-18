"""
src/vision_thread.py
=====================
Vision pipeline: Webcam → Face Detection → EA-Net → SharedState

EA-Net architecture (inferred from h-neen/facial-emotion-recognition):
  - Dual backbone: EfficientNet-B0 + InceptionV3
  - Attention modules: CAM (Channel) + SAM (Spatial)
  - Input: 48×48 grayscale → replicated to 3-channel RGB
  - Normalization: ImageNet mean/std (standard for pretrained backbones)
  - Output: 7-class logits → [Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral]

Thread design:
  - Runs at target_fps (8 by default) using a frame-skip strategy
  - Writes results to SharedState via update_emotion()
  - Shows an annotated webcam window if show_webcam_overlay=True
"""

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from shared_state import EMOTION_LABELS, SharedState

logger = logging.getLogger(__name__)


# ─── ImageNet normalisation (matches EA-Net training pipeline) ────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

PREPROCESS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((48, 48)),                      # FER2013 native resolution
    transforms.Grayscale(num_output_channels=3),      # Gray → 3-ch for backbones
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ─── EA-Net model stub (mirrors the real architecture from the repo) ──────────
# This stub is used when loading a checkpoint; the real model is in ea_net.py.
# If you have the original repo cloned, import build_model from there instead.

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.fc(self.avg(x).view(b, c))
        mx  = self.fc(self.max(x).view(b, c))
        return self.sigmoid(avg + mx).view(b, c, 1, 1) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return attn * x


class EANet(nn.Module):
    """
    Emotion Attention Network — dual-backbone with CBAM-style attention.
    Matches the architecture in h-neen/facial-emotion-recognition.

    If you have the original repo, replace this class with:
        from models.ea_net import build_model
        model = build_model(CFG)
    """
    def __init__(self, num_classes: int = 7):
        super().__init__()
        from torchvision.models import efficientnet_b0, inception_v3
        # EfficientNet-B0 backbone (features only)
        eff = efficientnet_b0(weights=None)
        self.efficient = nn.Sequential(*list(eff.children())[:-2])  # drop classifier
        eff_features = 1280

        # InceptionV3 backbone — use aux_logits=False for inference simplicity
        inc = inception_v3(weights=None, aux_logits=False)
        self.inception = nn.Sequential(*list(inc.children())[:-2])
        inc_features = 2048

        # Attention modules on fused features
        fused = eff_features + inc_features
        self.cam = ChannelAttention(fused)
        self.sam = SpatialAttention()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(fused, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # Upsample for InceptionV3 (needs ≥75px; EfficientNet is flexible)
        x_inc = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x_eff = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

        f_eff = self.efficient(x_eff)          # (B, 1280, H, W)
        f_inc = self.inception(x_inc)           # (B, 2048, H, W)

        # Align spatial dims before concat
        h = min(f_eff.shape[2], f_inc.shape[2])
        w = min(f_eff.shape[3], f_inc.shape[3])
        f_eff = F.adaptive_avg_pool2d(f_eff, (h, w))
        f_inc = F.adaptive_avg_pool2d(f_inc, (h, w))

        fused = torch.cat([f_eff, f_inc], dim=1)  # (B, 3328, H, W)
        fused = self.cam(fused)
        fused = self.sam(fused)
        fused = self.pool(fused).flatten(1)
        return self.classifier(fused)


# ─── Face detector helpers ────────────────────────────────────────────────────

def load_face_detector(backend: str = "mediapipe"):
    if backend == "mediapipe":
        try:
            import mediapipe as mp
            detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
            return ("mediapipe", detector)
        except Exception as e:
          	     logger.warning(f"mediapipe error ({e}); falling back to Haar cascade.")
    # Haar cascade fallback
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return ("haar", cv2.CascadeClassifier(cascade_path))


def detect_face_mediapipe(frame_rgb, detector):
    """Returns (x, y, w, h) of the largest face or None."""
    results = detector.process(frame_rgb)
    if not results.detections:
        return None
    h, w = frame_rgb.shape[:2]
    best = results.detections[0]
    bb = best.location_data.relative_bounding_box
    x1 = max(0, int(bb.xmin * w))
    y1 = max(0, int(bb.ymin * h))
    fw = int(bb.width * w)
    fh = int(bb.height * h)
    return (x1, y1, fw, fh)


def detect_face_haar(frame_gray, detector):
    faces = detector.detectMultiScale(
        frame_gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces) == 0:
        return None
    return tuple(faces[np.argmax(faces[:, 2])])  # largest by width


# ─── Vision Thread ────────────────────────────────────────────────────────────

class VisionThread(threading.Thread):
    """
    Runs webcam capture + EA-Net emotion inference in a daemon thread.
    Throttled to `target_fps` to save GPU headroom for the LLM.
    """

    def __init__(self, state: SharedState, cfg: dict):
        super().__init__(name="VisionThread", daemon=True)
        self.state = state
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[Vision] Device: {self.device}")

    def _load_model(self) -> nn.Module:
        model_path = Path(self.cfg["model_path"])
        logger.info(f"[Vision] Loading EA-Net from {model_path} ...")

        model = EANet(num_classes=7)

        if model_path.exists():
            ckpt = torch.load(model_path, map_location=self.device)
            # Handle both raw state_dict and wrapped checkpoint formats
            state_dict = ckpt.get("state", ckpt)
            model.load_state_dict(state_dict, strict=False)
            logger.info("[Vision] Checkpoint loaded successfully.")
        else:
            logger.warning(
                f"[Vision] WARNING: No checkpoint found at {model_path}. "
                "Running with random weights — place your trained ea_net_best.pth "
                "in the models/ directory."
            )

        model.eval()
        model.to(self.device)

        # Torch compile (PyTorch 2.x) for ~20% inference speedup
        try:
            # model = torch.compile(model, mode="reduce-overhead")
            logger.info("[Vision] torch.compile() skipped for Windows compatibility.")
        except Exception:
            pass

        return model

    @torch.inference_mode()
    def _infer(self, face_roi: np.ndarray, model: nn.Module) -> tuple[str, float, list]:
        """
        face_roi: BGR uint8 crop from OpenCV.
        Returns (label, confidence, probs_list).
        """
        tensor = PREPROCESS(face_roi).unsqueeze(0).to(self.device)
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().tolist()
        conf, idx = max(probs), probs.index(max(probs))
        return EMOTION_LABELS[idx], conf, probs

    def run(self):
        model = self._load_model()
        backend, detector = load_face_detector(self.cfg.get("detector", "mediapipe"))
        target_fps = self.cfg.get("target_fps", 8)
        frame_interval = 1.0 / target_fps
        conf_thresh = self.cfg.get("confidence_threshold", 0.45)
        smoothing = self.cfg.get("smoothing_frames", 5)
        show_overlay = self.cfg.get("show_webcam_overlay", True)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("[Vision] Cannot open webcam.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        logger.info("[Vision] Webcam started. Press Q in the overlay window to quit.")

        last_infer_ts = 0.0

        while not self.state.is_shutting_down:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            now = time.time()
            run_inference = (now - last_infer_ts) >= frame_interval

            face_box = None

            if run_inference:
                last_infer_ts = now
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if backend == "mediapipe":
                    face_box = detect_face_mediapipe(frame_rgb, detector)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    face_box = detect_face_haar(gray, detector)

                if face_box is not None:
                    x, y, w, h = face_box
                    # Expand crop by 20% for chin/forehead context
                    pad_x, pad_y = int(w * 0.1), int(h * 0.1)
                    fh, fw = frame.shape[:2]
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(fw, x + w + pad_x)
                    y2 = min(fh, y + h + pad_y)
                    roi = frame[y1:y2, x1:x2]

                    if roi.size > 0:
                        label, conf, probs = self._infer(roi, model)
                        if conf >= conf_thresh:
                            changed = self.state.update_emotion(label, conf, probs, smoothing)
                            if changed:
                                logger.info(
                                    f"[Vision] Emotion → {label} ({conf:.1%})"
                                )
                        else:
                            logger.debug(f"[Vision] Low confidence ({conf:.1%}), skipping.")
                else:
                    self.state.mark_no_face()

            # ── Webcam overlay ─────────────────────────────────────────────
            if show_overlay:
                disp = frame.copy()
                snap = self.state.snapshot()
                emotion_txt = f"{snap['emotion']}  {snap['confidence']:.0%}"
                face_txt = "Face: YES" if snap["face_detected"] else "Face: NO"

                cv2.putText(disp, emotion_txt, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 100), 2)
                cv2.putText(disp, face_txt, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.putText(disp, f"LLM: {'busy' if snap.get('llm_is_generating') else 'idle'}",
                            (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 255), 1)

                if face_box is not None:
                    x, y, w, h = face_box
                    cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 200, 100), 2)

                cv2.imshow("Emotive-Live | Press Q to quit", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self.state.request_shutdown()
                    break

        cap.release()
        cv2.destroyAllWindows()
        logger.info("[Vision] Thread stopped.")
