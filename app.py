# """Fire & Smoke Detection System — Streamlit front end."""
# from __future__ import annotations

# import tempfile
# import time
# from collections import Counter
# from pathlib import Path

# import cv2
# import numpy as np
# import streamlit as st
# from PIL import Image, ImageOps

# from utils import (
#     FireSmokeDetector,
#     alert_html,
#     apply_theme,
#     count_by_label,
#     render_header,
#     safe_html_metric,
# )

# st.set_page_config(page_title="Fire & Smoke Detection", page_icon="🔥", layout="wide")
# apply_theme()
# render_header()

# DEFAULT_WEIGHTS = "weights/best.pt"
# ALERT_HOLD_SECONDS = 1.5  # keep the webcam alert visible briefly to avoid flicker


# # --------------------------------------------------------------------------- #
# # Helpers
# # --------------------------------------------------------------------------- #
# @st.cache_resource(show_spinner="Loading YOLOv8 model...")
# def load_detector(weights_path: str) -> FireSmokeDetector:
#     return FireSmokeDetector(weights_path)


# def show_metrics(container, counts: Counter, total_conf: list[float]) -> None:
#     cols = container.columns(3)
#     avg = f"{np.mean(total_conf) * 100:.0f}%" if total_conf else "—"
#     cols[0].markdown(safe_html_metric("Fire", counts.get("fire", 0)), unsafe_allow_html=True)
#     cols[1].markdown(safe_html_metric("Smoke", counts.get("smoke", 0)), unsafe_allow_html=True)
#     cols[2].markdown(safe_html_metric("Avg confidence", avg), unsafe_allow_html=True)


# # --------------------------------------------------------------------------- #
# # Sidebar
# # --------------------------------------------------------------------------- #
# with st.sidebar:
#     st.header("⚙️ Controls")
#     mode = st.radio("Mode", ["Upload Image", "Upload Video", "Live Webcam Feed"])
#     confidence = st.slider("Confidence threshold", 0.10, 1.00, 0.35, 0.05)
#     weights_path = st.text_input("Weights path", DEFAULT_WEIGHTS)
#     st.caption("Train on Colab, then place `best.pt` in `weights/`.")

# if not Path(weights_path).is_file():
#     st.error(
#         f"Model weights not found at `{weights_path}`. Train the model with "
#         "`train_yolov8.ipynb`, download `best.pt`, and put it in the `weights/` folder."
#     )
#     st.stop()

# try:
#     detector = load_detector(weights_path)
# except Exception as exc:  # corrupted file, incompatible version, etc.
#     st.error(f"Could not load the model: {exc}")
#     st.stop()


# # --------------------------------------------------------------------------- #
# # Mode 1: image
# # --------------------------------------------------------------------------- #
# def run_image_mode() -> None:
#     uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
#     if not uploaded:
#         st.info("Upload an image to start detection.")
#         return

#     image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
#     frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

#     with st.spinner("Detecting..."):
#         annotated, detections = detector.predict(frame_bgr, conf=confidence)

#     counts = count_by_label(detections)
#     st.markdown(alert_html(counts), unsafe_allow_html=True)
#     show_metrics(st, counts, [d.confidence for d in detections])

#     left, right = st.columns(2)
#     left.subheader("Original")
#     left.image(image, use_container_width=True)
#     right.subheader("Detections")
#     right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

#     if detections:
#         st.subheader("Detection details")
#         st.dataframe(
#             [
#                 {
#                     "Class": d.label,
#                     "Confidence": f"{d.confidence * 100:.1f}%",
#                     "Box (x1,y1,x2,y2)": str(d.box),
#                 }
#                 for d in detections
#             ],
#             use_container_width=True,
#         )


# # --------------------------------------------------------------------------- #
# # Mode 2: video
# # --------------------------------------------------------------------------- #
# def run_video_mode() -> None:
#     uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
#     frame_skip = st.sidebar.slider("Process every Nth frame", 1, 10, 2)
#     if not uploaded:
#         st.info("Upload an MP4 or AVI video to start detection.")
#         return
#     if not st.button("▶ Start processing", type="primary"):
#         return

#     suffix = Path(uploaded.name).suffix or ".mp4"
#     with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
#         tmp_in.write(uploaded.read())
#         in_path = tmp_in.name
#     out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

#     cap = cv2.VideoCapture(in_path)
#     if not cap.isOpened():
#         st.error("Could not open the video file.")
#         return

#     total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
#     fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / frame_skip, (width, height))

#     alert_box = st.empty()
#     metrics_box = st.container()
#     frame_box = st.empty()
#     progress = st.progress(0.0, text="Processing...")

#     totals: Counter = Counter()
#     confs: list[float] = []
#     frames_with_hit = 0
#     idx = processed = 0
#     start = time.time()

#     try:
#         while True:
#             ok, frame = cap.read()
#             if not ok:
#                 break
#             idx += 1
#             if (idx - 1) % frame_skip:
#                 continue

#             annotated, detections = detector.predict(frame, conf=confidence)
#             writer.write(annotated)
#             processed += 1

#             counts = count_by_label(detections)
#             totals.update(counts)
#             confs.extend(d.confidence for d in detections)
#             frames_with_hit += bool(detections)

#             alert_box.markdown(alert_html(counts), unsafe_allow_html=True)
#             frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
#             progress.progress(min(idx / total, 1.0), text=f"Frame {idx}/{total}")
#     finally:
#         cap.release()
#         writer.release()

#     progress.empty()
#     elapsed = time.time() - start
#     st.success(
#         f"Done: {processed} frames analysed in {elapsed:.1f}s · "
#         f"{frames_with_hit} frame(s) contained fire/smoke."
#     )
#     show_metrics(metrics_box, totals, confs)

#     with open(out_path, "rb") as fh:
#         st.download_button("⬇ Download annotated video", fh.read(), "fire_smoke_output.mp4", "video/mp4")


# # --------------------------------------------------------------------------- #
# # Mode 3: live webcam
# # --------------------------------------------------------------------------- #
# def run_webcam_mode() -> None:
#     cam_index = st.sidebar.number_input("Camera index", 0, 10, 0)
#     st.info("Runs on the machine hosting the app (local use). Toggle the switch to start or stop.")
#     run = st.toggle("📷 Start webcam monitoring")

#     alert_box = st.empty()
#     frame_box = st.empty()
#     fps_box = st.empty()
#     if not run:
#         return

#     cap = cv2.VideoCapture(int(cam_index))
#     if not cap.isOpened():
#         st.error("Could not access the webcam. Check the camera index and permissions.")
#         return

#     last_hit = 0.0
#     last_counts: Counter = Counter()
#     prev = time.time()
#     try:
#         while True:
#             ok, frame = cap.read()
#             if not ok:
#                 st.warning("Lost connection to the camera.")
#                 break

#             annotated, detections = detector.predict(frame, conf=confidence)
#             counts = count_by_label(detections)
#             now = time.time()
#             if detections:
#                 last_hit, last_counts = now, counts
#             shown = last_counts if now - last_hit < ALERT_HOLD_SECONDS else Counter()

#             alert_box.markdown(alert_html(shown), unsafe_allow_html=True)
#             frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
#             fps_box.caption(f"{1 / max(now - prev, 1e-6):.1f} FPS")
#             prev = now
#     finally:
#         cap.release()


# # --------------------------------------------------------------------------- #
# # Router
# # --------------------------------------------------------------------------- #
# if mode == "Upload Image":
#     run_image_mode()
# elif mode == "Upload Video":
#     run_video_mode()
# else:
#     run_webcam_mode()





"""Fire & Smoke Detection System — Streamlit front end."""
from __future__ import annotations

import base64
import io
import math
import struct
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

from utils import (
    FireSmokeDetector,
    alert_html,
    apply_theme,
    count_by_label,
    render_header,
    safe_html_metric,
)

st.set_page_config(page_title="Fire & Smoke Detection", page_icon="🔥", layout="wide")
apply_theme()
render_header()

DEFAULT_WEIGHTS = "weights/best.pt"
ALERT_HOLD_SECONDS = 1.5   # webcam banner thori der tak rukta hai taake flicker na ho
SOUND_COOLDOWN = 4.0       # do beeps ke beech kam az kam itne seconds


# --------------------------------------------------------------------------- #
# Alert sound
# --------------------------------------------------------------------------- #
def make_beep_wav() -> bytes:
    rate = 22050
    frames = bytearray()
    for _ in range(3):  # teen beep
        for i in range(int(rate * 0.25)):
            frames += struct.pack("<h", int(20000 * math.sin(2 * math.pi * 880 * i / rate)))
        frames += b"\x00\x00" * int(rate * 0.1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return buf.getvalue()


BEEP = make_beep_wav()
BEEP_B64 = base64.b64encode(BEEP).decode()


def play_beep(placeholder, n: int) -> None:
    """Play the alert beep through an HTML audio tag (works on any Streamlit version)."""
    with placeholder.container():
        components.html(
            f'<!-- {n} --><audio autoplay>'
            f'<source src="data:audio/wav;base64,{BEEP_B64}" type="audio/wav"></audio>',
            height=0,
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_detector(weights_path: str) -> FireSmokeDetector:
    return FireSmokeDetector(weights_path)


def show_metrics(container, counts: Counter, total_conf: list[float]) -> None:
    cols = container.columns(3)
    avg = f"{np.mean(total_conf) * 100:.0f}%" if total_conf else "—"
    cols[0].markdown(safe_html_metric("Fire", counts.get("fire", 0)), unsafe_allow_html=True)
    cols[1].markdown(safe_html_metric("Smoke", counts.get("smoke", 0)), unsafe_allow_html=True)
    cols[2].markdown(safe_html_metric("Avg confidence", avg), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Controls")
    mode = st.radio("Mode", ["Upload Image", "Upload Video", "Live Webcam Feed"])
    confidence = st.slider("Confidence threshold", 0.10, 1.00, 0.30, 0.05)
    sound_on = st.checkbox("🔔 Sound alert", value=True)
    weights_path = st.text_input("Weights path", DEFAULT_WEIGHTS)
    st.caption("Train on Colab, then place `best.pt` in `weights/`.")

if not Path(weights_path).is_file():
    st.error(
        f"Model weights not found at `{weights_path}`. Train the model with "
        "`train_yolov8.ipynb`, download `best.pt`, and put it in the `weights/` folder."
    )
    st.stop()

try:
    detector = load_detector(weights_path)
except Exception as exc:  # corrupted file, incompatible version, etc.
    st.error(f"Could not load the model: {exc}")
    st.stop()


# --------------------------------------------------------------------------- #
# Mode 1: image
# --------------------------------------------------------------------------- #
def run_image_mode() -> None:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if not uploaded:
        st.info("Upload an image to start detection.")
        return

    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    with st.spinner("Detecting..."):
        annotated, detections = detector.predict(frame_bgr, conf=confidence)

    counts = count_by_label(detections)
    st.markdown(alert_html(counts), unsafe_allow_html=True)
    if detections and sound_on:
        play_beep(st.empty(), 0)
    show_metrics(st, counts, [d.confidence for d in detections])

    left, right = st.columns(2)
    left.subheader("Original")
    left.image(image, use_container_width=True)
    right.subheader("Detections")
    right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    if detections:
        st.subheader("Detection details")
        st.dataframe(
            [
                {
                    "Class": d.label,
                    "Confidence": f"{d.confidence * 100:.1f}%",
                    "Box (x1,y1,x2,y2)": str(d.box),
                }
                for d in detections
            ],
            use_container_width=True,
        )


# --------------------------------------------------------------------------- #
# Mode 2: video
# --------------------------------------------------------------------------- #
def run_video_mode() -> None:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    frame_skip = st.sidebar.slider("Process every Nth frame", 1, 10, 2)
    if not uploaded:
        st.info("Upload an MP4 or AVI video to start detection.")
        return
    if not st.button("▶ Start processing", type="primary"):
        return

    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        tmp_in.write(uploaded.read())
        in_path = tmp_in.name
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        st.error("Could not open the video file.")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / frame_skip, (width, height))

    alert_box = st.empty()
    sound_box = st.empty()
    metrics_box = st.container()
    frame_box = st.empty()
    progress = st.progress(0.0, text="Processing...")

    totals: Counter = Counter()
    confs: list[float] = []
    frames_with_hit = 0
    idx = processed = 0
    last_sound = 0.0
    beep_count = 0
    start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % frame_skip:
                continue

            annotated, detections = detector.predict(frame, conf=confidence)
            writer.write(annotated)
            processed += 1

            counts = count_by_label(detections)
            totals.update(counts)
            confs.extend(d.confidence for d in detections)
            frames_with_hit += bool(detections)

            now = time.time()
            if detections and sound_on and now - last_sound > SOUND_COOLDOWN:
                beep_count += 1
                play_beep(sound_box, beep_count)
                last_sound = now
            elif now - last_sound > 3:
                sound_box.empty()

            alert_box.markdown(alert_html(counts), unsafe_allow_html=True)
            frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            progress.progress(min(idx / total, 1.0), text=f"Frame {idx}/{total}")
    finally:
        cap.release()
        writer.release()

    sound_box.empty()
    progress.empty()
    elapsed = time.time() - start
    st.success(
        f"Done: {processed} frames analysed in {elapsed:.1f}s · "
        f"{frames_with_hit} frame(s) contained fire/smoke."
    )
    show_metrics(metrics_box, totals, confs)

    with open(out_path, "rb") as fh:
        st.download_button("⬇ Download annotated video", fh.read(), "fire_smoke_output.mp4", "video/mp4")


# --------------------------------------------------------------------------- #
# Mode 3: live webcam
# --------------------------------------------------------------------------- #
def run_webcam_mode() -> None:
    cam_index = st.sidebar.number_input("Camera index", 0, 10, 0)
    st.info("Runs on the machine hosting the app (local use). Toggle the switch to start or stop.")
    run = st.toggle("📷 Start webcam monitoring")

    alert_box = st.empty()
    frame_box = st.empty()
    fps_box = st.empty()
    sound_box = st.empty()
    if not run:
        return

    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.error("Could not access the webcam. Check the camera index and permissions.")
        return

    last_hit = 0.0
    last_sound = 0.0
    beep_count = 0
    last_counts: Counter = Counter()
    prev = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Lost connection to the camera.")
                break

            annotated, detections = detector.predict(frame, conf=confidence)
            counts = count_by_label(detections)
            now = time.time()
            if detections:
                last_hit, last_counts = now, counts
                if sound_on and now - last_sound > SOUND_COOLDOWN:
                    beep_count += 1
                    play_beep(sound_box, beep_count)
                    last_sound = now
            elif now - last_sound > 3:
                sound_box.empty()
            shown = last_counts if now - last_hit < ALERT_HOLD_SECONDS else Counter()

            alert_box.markdown(alert_html(shown), unsafe_allow_html=True)
            frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            fps_box.caption(f"{1 / max(now - prev, 1e-6):.1f} FPS")
            prev = now
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if mode == "Upload Image":
    run_image_mode()
elif mode == "Upload Video":
    run_video_mode()
else:
    run_webcam_mode()