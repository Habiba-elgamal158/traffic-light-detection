import tempfile
from pathlib import Path

import streamlit as st

from model.predict import MODEL_PATH, inference, process_video
from model.preprocess import read_image

st.set_page_config(page_title="Traffic light detection", page_icon="🚦")
st.title("Traffic light detection")
st.write("Find traffic lights and read their state: red, yellow or green.")

if not MODEL_PATH.exists():
    st.error(f"Model file is missing. Put it at model/{MODEL_PATH.name}")
    st.stop()

conf = st.sidebar.slider("Minimum confidence", 0.05, 0.9, 0.3, 0.05)
source = st.radio("Input", ["Image", "Webcam", "Video"], horizontal=True)


def show(file):
    annotated, detections = inference(read_image(file), conf)
    st.image(annotated, channels="BGR")
    if detections:
        st.table(detections)
    else:
        st.info("No traffic lights found. Try a lower confidence or a clearer picture.")


if source == "Image":
    file = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])
    if file:
        show(file)
elif source == "Webcam":
    file = st.camera_input("Take a picture of a traffic light")
    if file:
        show(file)
else:
    file = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"])
    if file and st.button("Detect lights in video"):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"input{Path(file.name).suffix}"
            out = Path(tmp) / "output.mp4"
            src.write_bytes(file.getbuffer())
            bar = st.progress(0.0, text="Processing video")
            process_video(src, out, conf, lambda p: bar.progress(p, text="Processing video"))
            data = out.read_bytes()
        st.video(data)
        st.download_button("Download result", data, "detected.mp4", "video/mp4")
