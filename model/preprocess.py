import cv2
import numpy as np

MAX_WIDTH = 1920


def resize(image):
    h, w = image.shape[:2]
    if w <= MAX_WIDTH:
        return image
    return cv2.resize(image, (MAX_WIDTH, int(h * MAX_WIDTH / w)))


def read_image(file):
    data = np.frombuffer(file.getvalue(), np.uint8)
    return resize(cv2.imdecode(data, cv2.IMREAD_COLOR))
