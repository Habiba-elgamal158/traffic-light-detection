import tempfile
from pathlib import Path
import streamlit as st
from model.predict import MODEL_PATH, inference, process_video
from model.preprocess import read_image

st.set_page_config(page_title="Traffic light detection", page_icon="🚦")
st.title("🚦 Traffic light detection")
st.write("Upload a road scene and see which light is showing.")

st.markdown("""
<style>
h1 {color:#FFC400 !important;}
.signal {display:flex; justify-content:center; gap:22px; background:#05080F;
         border-radius:60px; padding:14px; margin:12px auto; max-width:300px;}
.lamp {width:56px; height:56px; border-radius:50%; opacity:.18;}
.lamp.on {opacity:1; box-shadow:0 0 22px 4px currentColor;}
</style>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error(f"Model file is missing. Put it at model/{MODEL_PATH.name}")
    st.stop()

conf = st.sidebar.slider("Minimum confidence", 0.05, 0.9, 0.3, 0.05)
source = st.radio("Input", ["Image", "Webcam", "Video"], horizontal=True)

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
            src.write_bytes(file.getbuffer())
            bar = st.progress(0.0, text="Processing video")
            process_video(src, out, conf, lambda p: bar.progress(p, text="Processing video"))
            data = out.read_bytes()
        st.video(data)
        st.download_button("Download result", data, "detected.mp4", "video/mp4")
