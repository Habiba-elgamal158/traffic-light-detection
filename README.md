# Traffic Light Detection

Detects traffic lights and classifies their state (red, yellow, green) from images, webcam snapshots and videos, using YOLOv8s with a Streamlit interface.

## Demo
- [Live app](https://traffic-light-detection-ufesjz4krtxsbexn64dse3.streamlit.app/)
- [Demo video](https://drive.google.com/file/d/1wA0eKwWLRW6IizND2YFi8j_wL-KbV10m/view?usp=sharing)

## Features
- Image upload, webcam snapshot and video upload
- Bounding boxes with light state and confidence
- Adjustable confidence threshold

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
```
app.py                          Streamlit app
model/predict.py                Model loading and inference
model/preprocess.py             Image preprocessing
model/traffic_light_best.pt     Trained model
traffic-light-detection.ipynb   EDA, training and evaluation
```

## Dataset
[LISA Traffic Light Dataset](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset). Every 5th frame was used, split by video sequence.

## Results (test set)
| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8n, 640 (baseline) | 0.46 | 0.40 | 0.39 | 0.16 |
| YOLOv8s, 960 (final) | 0.64 | 0.54 | 0.58 | 0.23 |

## Limitations
The model was trained on US roads only. Yellow is the weakest class because it has few examples, and small or distant lights are harder to detect.

## Contributions
This is an individual project. All work was done by YOUR_NAME.
