import tempfile
from pathlib import Path

import streamlit as st

from model.predict import MODEL_PATH, inference, process_video
from model.preprocess import read_image

st.set_page_config(page_title="Traffic light detection", page_icon="🚦", layout="centered")

st.markdown("""
<style>
.sign {background:#00694E; color:white; border-radius:14px; padding:6px; margin-bottom:20px;}
.sign div {border:3px solid white; border-radius:10px; padding:18px 22px;}
.sign h1 {color:white; font-size:2rem; margin:0; padding:0;}
.sign p {margin:6px 0 0; font-size:1.05rem;}
.signal {display:flex; justify-content:center; gap:22px; background:#1F2933;
         border-radius:60px; padding:14px; margin:12px auto; max-width:300px;}
.lamp {width:56px; height:56px; border-radius:50%; opacity:.18;}
.lamp.on {opacity:1; box-shadow:0 0 22px 4px currentColor;}
</style>
<div class="sign"><div>
<h1>Traffic light detection</h1>
<p>Upload a road scene and see which light is showing.</p>
</div></div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error(f"Model file is missing. Put it at model/{MODEL_PATH.name}")
    st.stop()

COLORS = {"red": "#FF3B30", "yellow": "#FFC400", "green": "#22C55E"}


def signal(states):
    lamps = "".join(
        f'<div class="lamp {"on" if name in states else ""}" style="background:{c};color:{c}"></div>'
        for name, c in COLORS.items()
    )
    st.markdown(f'<div class="signal">{lamps}</div>', unsafe_allow_html=True)


def show(file):
    with st.spinner("Looking for traffic lights"):
        annotated, detections = inference(read_image(file), conf)
    signal({d["State"] for d in detections})
    st.image(annotated, channels="BGR", use_container_width=True)
    if detections:
        st.table(detections)
    else:
        st.info("No traffic lights found. Try a lower confidence or a clearer picture.")


conf = st.sidebar.slider("Minimum confidence", 0.05, 0.9, 0.3, 0.05)
source = st.radio("Input", ["Image", "Webcam", "Video"], horizontal=True)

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
    if file and st.button("Detect lights in video", type="primary"):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"input{Path(file.name).suffix}"
            out = Path(tmp) / "output.mp4"
