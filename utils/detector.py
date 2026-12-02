# """YOLOv8 inference wrapper for the Fire & Smoke Detection System."""
# from __future__ import annotations

# from collections import Counter
# from dataclasses import dataclass
# from pathlib import Path
# from typing import List, Optional, Tuple

# import cv2
# import numpy as np
# import torch
# from ultralytics import YOLO

# # BGR colours used when drawing boxes (OpenCV convention).
# CLASS_COLORS = {
#     "fire": (0, 60, 255),     # vivid red-orange
#     "smoke": (170, 170, 170),  # grey
# }
# DEFAULT_COLOR = (0, 255, 0)
# FONT = cv2.FONT_HERSHEY_SIMPLEX


# @dataclass
# class Detection:
#     label: str
#     confidence: float
#     box: Tuple[int, int, int, int]  # x1, y1, x2, y2


# def _pick_device() -> str:
#     if torch.cuda.is_available():
#         return "cuda:0"
#     if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
#         return "mps"
#     return "cpu"



# def count_by_label(detections: List[Detection]) -> Counter:
#     """Return {label: count} for a list of detections."""
#     return Counter(d.label for d in detections)


# class FireSmokeDetector:
#     """Loads a YOLOv8 weights file and runs annotated inference on BGR frames."""

#     def __init__(self, weights_path: str | Path, device: Optional[str] = None):
#         weights_path = Path(weights_path)
#         if not weights_path.is_file():
#             raise FileNotFoundError(f"Weights file not found: {weights_path}")
#         self.device = device or _pick_device()
#         self.model = YOLO(str(weights_path))
#         self.names = {int(k): str(v).lower() for k, v in self.model.names.items()}

#     def predict(
#         self, frame_bgr: np.ndarray, conf: float = 0.25, imgsz: int = 640
#     ) -> Tuple[np.ndarray, List[Detection]]:
#         """Run inference. Returns (annotated BGR frame, detections)."""
#         result = self.model.predict(
#             frame_bgr, conf=conf, imgsz=imgsz, device=self.device, verbose=False
#         )[0]

#         detections: List[Detection] = []
#         if result.boxes is not None:
#             for box in result.boxes:
#                 cls_id = int(box.cls[0])
#                 x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
#                 detections.append(
#                     Detection(
#                         label=self.names.get(cls_id, str(cls_id)),
#                         confidence=float(box.conf[0]),
#                         box=(x1, y1, x2, y2),
#                     )
#                 )
#         return self._draw(frame_bgr, detections), detections

#     @staticmethod
#     def _draw(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
#         out = frame.copy()
#         h, w = out.shape[:2]
#         thickness = max(2, round(min(h, w) / 300))
#         scale = max(0.5, min(h, w) / 900)
#         text_thickness = max(1, thickness - 1)

#         for det in detections:
#             x1, y1, x2, y2 = det.box
#             color = CLASS_COLORS.get(det.label, DEFAULT_COLOR)
#             cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

#             text = f"{det.label} {det.confidence * 100:.0f}%"
#             (tw, th), base = cv2.getTextSize(text, FONT, scale, text_thickness)
#             top = max(y1, th + base + 4)  # keep the label inside the frame
#             cv2.rectangle(out, (x1, top - th - base - 4), (x1 + tw + 6, top), color, -1)
#             cv2.putText(
#                 out, text, (x1 + 3, top - base - 2), FONT, scale,
#                 (255, 255, 255), text_thickness, cv2.LINE_AA,
#             )
#         return out.


"""YOLOv8 inference wrapper for the Fire & Smoke Detection System."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# BGR colours used when drawing boxes (OpenCV convention).
CLASS_COLORS = {
    "fire": (0, 60, 255),     # vivid red-orange
    "smoke": (170, 170, 170),  # grey
}
DEFAULT_COLOR = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Detection:
    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _normalize_label(name: str) -> str:
    """Map any dataset class name (e.g. 'Fire-Smoke', 'Flame') to 'fire' or 'smoke'."""
    n = name.lower()
    if "fire" in n or "flame" in n:
        return "fire"
    if "smoke" in n:
        return "smoke"
    return n


def count_by_label(detections: List[Detection]) -> Counter:
    """Return {label: count} for a list of detections."""
    return Counter(d.label for d in detections)


class FireSmokeDetector:
    """Loads a YOLOv8 weights file and runs annotated inference on BGR frames."""

    def __init__(self, weights_path: str | Path, device: Optional[str] = None):
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        self.device = device or _pick_device()
        self.model = YOLO(str(weights_path))
        self.names = {int(k): _normalize_label(str(v)) for k, v in self.model.names.items()}

    def predict(
        self, frame_bgr: np.ndarray, conf: float = 0.25, imgsz: int = 640
    ) -> Tuple[np.ndarray, List[Detection]]:
        """Run inference. Returns (annotated BGR frame, detections)."""
        result = self.model.predict(
            frame_bgr, conf=conf, imgsz=imgsz, device=self.device, verbose=False
        )[0]

        detections: List[Detection] = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=self.names.get(cls_id, str(cls_id)),
                        confidence=float(box.conf[0]),
                        box=(x1, y1, x2, y2),
                    )
                )
        return self._draw(frame_bgr, detections), detections

    @staticmethod
    def _draw(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        thickness = max(2, round(min(h, w) / 300))
        scale = max(0.5, min(h, w) / 900)
        text_thickness = max(1, thickness - 1)

        for det in detections:
            x1, y1, x2, y2 = det.box
            color = CLASS_COLORS.get(det.label, DEFAULT_COLOR)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            text = f"{det.label} {det.confidence * 100:.0f}%"
            (tw, th), base = cv2.getTextSize(text, FONT, scale, text_thickness)
            top = max(y1, th + base + 4)  # keep the label inside the frame
            cv2.rectangle(out, (x1, top - th - base - 4), (x1 + tw + 6, top), color, -1)
            cv2.putText(
                out, text, (x1 + 3, top - base - 2), FONT, scale,
                (255, 255, 255), text_thickness, cv2.LINE_AA,
            )
        return out
