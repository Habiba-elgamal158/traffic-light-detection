from functools import lru_cache
from pathlib import Path
import cv2
import imageio.v2 as imageio
from ultralytics import YOLO
from model.preprocess import resize

MODEL_PATH = Path(__file__).parent / "traffic_light_best.pt"
IMAGE_SIZE = 960

@lru_cache(maxsize=1)
def load_model():
    return YOLO(str(MODEL_PATH))


def inference(data, conf=0.3):
    result = load_model().predict(data, imgsz=IMAGE_SIZE, conf=conf, verbose=False)[0]
    detections = [
        {"State": result.names[int(box.cls)], "Confidence": f"{float(box.conf):.0%}"}
        for box in result.boxes
    ]
    return result.plot(), detections

def process_video(src, out, conf=0.3, on_progress=None):
    capture = cv2.VideoCapture(str(src))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264")
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        annotated, _ = inference(resize(frame), conf)
        writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        count += 1
        if on_progress:
            on_progress(min(count / total, 1.0))
    capture.release()
    writer.close()
