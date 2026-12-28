"""Extract hand landmarks from the ASL Alphabet dataset.

Downloads the dataset from Kaggle, runs MediaPipe's HandLandmarker on every
image, and saves the results for train_model.py. Images in which no hand is
detected are skipped.

Outputs, written to data/:
    train_landmarks.npy: Array of shape (N, 63) with the x, y and z values of
        the 21 landmarks for each detected hand.
    train_labels.npy: Array of shape (N,) with the matching class indices.
    landmarks_partial.npy, labels_partial.npy: Periodic checkpoints of the same
        data, kept in case the run is interrupted.

Usage:
    python training/get_data.py
"""

import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2 as cv
import kagglehub
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tqdm import tqdm

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_PATH = PROJECT_DIR / "models" / "hand_landmarker.task"
NUM_WORKERS = 5  # Adjust to suit the CPU.

# The data folder is not tracked by Git, so a fresh clone does not include it.
DATA_DIR.mkdir(exist_ok=True)

# The Tasks API does not bundle a model, so fetch it on the first run.
if not MODEL_PATH.exists():
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# Loading from bytes avoids MediaPipe's path-handling issues on Windows.
with open(MODEL_PATH, "rb") as f:
    MODEL_BYTES = f.read()

path = kagglehub.dataset_download("grassknoted/asl-alphabet")
train_dir = os.path.join(path, "asl_alphabet_train", "asl_alphabet_train")

# Sorting keeps class indices stable between runs. The label list in
# asl_tracker.py relies on this order.
classes = sorted(os.listdir(train_dir))
class_to_idx = {cls: i for i, cls in enumerate(classes)}

filepaths = []
labels = []
for cls in classes:
    cls_dir = os.path.join(train_dir, cls)
    for fname in os.listdir(cls_dir):
        filepaths.append(os.path.join(cls_dir, fname))
        labels.append(class_to_idx[cls])

print(f"Total images: {len(filepaths)}")

# Landmarkers are costly to create, so each worker thread keeps its own and reuses it.
# They are also tracked in a list so the main thread can close them.
thread_local = threading.local()
all_landmarkers = []


def init_worker():
    """Create the landmarker for the current worker thread."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=MODEL_BYTES),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    thread_local.landmarker = vision.HandLandmarker.create_from_options(options)
    all_landmarkers.append(thread_local.landmarker)


def process_image(filepath, label):
    """Extract the landmarks of the hand in an image.

    Args:
        filepath: Path to the image file.
        label: Class index of the image.

    Returns:
        A (landmarks, label) tuple, where landmarks is a flat list of 63 values.
        Both are None if the image is unreadable or contains no detectable hand.
    """
    image = cv.imread(filepath)
    if image is None:
        return None, None

    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

    result = thread_local.landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None, None

    lm = []
    for point in result.hand_landmarks[0]:
        lm.extend([point.x, point.y, point.z])
    return lm, label


landmarks = []
labels_out = []

try:
    with ThreadPoolExecutor(max_workers=NUM_WORKERS, initializer=init_worker) as executor:
        futures = [
            executor.submit(process_image, fp, lbl)
            for fp, lbl in zip(filepaths, labels)
        ]

        # Results arrive in completion order, so each one carries its own label.
        for i, future in enumerate(tqdm(as_completed(futures), total=len(futures)), start=1):
            lm, lbl = future.result()
            if lm is not None:
                landmarks.append(lm)
                labels_out.append(lbl)

            if i % 1000 == 0:
                np.save(DATA_DIR / "landmarks_partial.npy", np.array(landmarks))
                np.save(DATA_DIR / "labels_partial.npy", np.array(labels_out))
                tqdm.write(f"Saved checkpoint at {i} images")
finally:
    for landmarker in all_landmarkers:
        landmarker.close()

np.save(DATA_DIR / "train_landmarks.npy", np.array(landmarks))
np.save(DATA_DIR / "train_labels.npy", np.array(labels_out))

print(f"Finished: hands detected in {len(landmarks)} of {len(filepaths)} images.")