# workaround to run inference on Jetson Nano
import numpy as np

if not hasattr(np, "bool"):
    np.bool = bool
# ------------------

from ultralytics import YOLO

MODEL_PATH = "./models/yolov11n_4classes.engine"
IMAGE_PATH = "./examples/example.jpg"

if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    prediction = model.predict(IMAGE_PATH, save=False)[0]
    print("------------")
    print("Prediction was successfull!!!")
    print(prediction)
