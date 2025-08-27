# workaround to run inference on Jetson Nano
import numpy as np

if not hasattr(np, "bool"):
    np.bool = bool
# ------------------

import gc
import os
import time
from collections import Counter, deque

import cv2
import psutil
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from pill_postprocess import add_color_tags
from utils import get_bool_env, get_int_env

app = FastAPI()
app.mount("/templates", StaticFiles(directory="templates"), name="templates")

MODEL_PATH = "./models/yolov11_v4.pt"
CAMERA_INDEX = 0
CONF_THRES = 0.2
FRAME_WIDTH = 1280
FRAME_HEIGHT = 960
INFERENCE_FRAME_WIDTH = 640
INFERENCE_FRAME_HEIGHT = 640
DEBUG = get_bool_env("DEBUG")
SKIP_FRAMES = get_int_env("SKIP_FRAMES", 0)

print("-" * 30)
print("DEBUG", DEBUG)
print("SKIP_FRAMES", SKIP_FRAMES)

# queue to calculate avg statistics
frame_reading_window = deque(maxlen=30)
inference_window = deque(maxlen=30)
plot_window = deque(maxlen=30)
color_tagging_window = deque(maxlen=30)
encoding_window = deque(maxlen=30)
total_loop_iter_window = deque(maxlen=30)

if DEBUG:
    process = psutil.Process(os.getpid())

# Load model and warm-up
model = YOLO(MODEL_PATH)
for i in range(3):
    model.predict("./examples/example.png", save=False)


@app.get("/")
async def get():
    return FileResponse("templates/index.html")


@app.websocket("/ws/video")
async def video_stream(websocket: WebSocket):
    await websocket.accept()
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    frame_cnt = 0
    time_checkpoint = time.perf_counter()
    fps = 1

    try:
        while cap.isOpened():
            time_loop_start = time.perf_counter()
            time_read_start = time_loop_start
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab a frame")
                break
            time_read_end = time.perf_counter()

            verbose = frame_cnt % 60 == 0 and DEBUG
            skip_frame = SKIP_FRAMES > 0 and frame_cnt % (SKIP_FRAMES + 1) != 0

            if not skip_frame:
                time_inference_start = time.perf_counter()
                results = model(
                    frame,
                    imgsz=(INFERENCE_FRAME_HEIGHT, INFERENCE_FRAME_WIDTH),
                    conf=CONF_THRES,
                    verbose=verbose,
                )[0]
                time_inference_end = time.perf_counter()

                time_plot_start = time.perf_counter()
                annotated = results.plot(
                    conf=True, line_width=1, font_size=18, save=False
                )
                time_plot_end = time.perf_counter()
            else:
                time_plot_start = time.perf_counter()
                annotated = results.plot(
                    img=frame, conf=True, line_width=1, font_size=18, save=False
                )
                time_plot_end = time.perf_counter()

            # time_color_start = time.perf_counter()
            # stats = add_color_tags(annotated, results)
            # time_color_end = time.perf_counter()

            # cls_ids = results.boxes.cls.int().tolist()
            # counts = Counter(cls_ids)
            # total = sum(counts.values())

            time_encode_start = time.perf_counter()
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            _, buffer = cv2.imencode(".jpg", annotated, encode_param)
            time_encode_end = time.perf_counter()
            time_loop_end = time_encode_end

            # calculate avg time statistics
            frame_reading_window.append((time_read_end - time_read_start) * 1_000)
            frame_reading_avg = int(
                sum(frame_reading_window) / len(frame_reading_window)
            )

            inference_window.append((time_inference_end - time_inference_start) * 1_000)
            inference_avg = int(sum(inference_window) / len(inference_window))

            plot_window.append((time_plot_end - time_plot_start) * 1_000)
            plot_avg = int(sum(plot_window) / len(plot_window))

            # color_tagging_window.append((time_color_end - time_color_start) * 1_000)
            # color_tagging_avg = int(
            #     sum(color_tagging_window) / len(color_tagging_window)
            # )

            encoding_window.append((time_encode_end - time_encode_start) * 1_000)
            encoding_avg = int(sum(encoding_window) / len(encoding_window))

            total_loop_iter_window.append((time_loop_end - time_loop_start) * 1_000)
            total_loop_avg = int(
                sum(total_loop_iter_window) / len(total_loop_iter_window)
            )

            if frame_cnt % 30 == 0:
                fps = round(30 / (time.perf_counter() - time_checkpoint), 1)
                time_checkpoint = time.perf_counter()
            await websocket.send_json(
                {
                    # "total": total,
                    "fps": fps,
                    # "class_counts": stats,
                }
            )

            await websocket.send_bytes(buffer.tobytes())

            if frame_cnt % 60 == 0:
                if DEBUG:
                    # Log RAM usage
                    ram_usage_mb = process.memory_info().rss / 1024**2
                    print(f"RAM usage: {ram_usage_mb:.2f} MB")
                    print(f"Frame reading took {frame_reading_avg} ms")
                    print(f"Inference took {inference_avg} ms")
                    print(f"Plotting took {plot_avg} ms")
                    # print(f"Color tagging took {color_tagging_avg} ms")
                    print(f"Frame encoding took {encoding_avg} ms")
                    print(f"Total loop iteration took {total_loop_avg} ms")
                    print(f"FPS: {fps}")

                # Explicitly delete large objects and run garbage collection
                # del annotated, stats
                del annotated
                gc.collect()

            frame_cnt += 1
    except Exception as e:
        print(f"WebSocket closed: {e}")
    finally:
        cap.release()
