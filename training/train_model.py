"""Train the ASL letter classifier on hand landmarks.

Reads the landmarks and labels produced by get_data.py, trains a small dense
network, reports its accuracy on held-out data, and saves it as
models/asl_tracker_lm.keras for asl_tracker.py. An existing model is overwritten.

Usage:
    python training/train_model.py
"""

from pathlib import Path

import tensorflow as tf
from sklearn.model_selection import train_test_split
import numpy as np 

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_PATH = PROJECT_DIR / "models" / "asl_tracker_lm.keras"

X_data = np.load(DATA_DIR / "train_landmarks.npy")
Y_data = np.load(DATA_DIR / "train_labels.npy")

print("Data shape:", X_data.shape, "Labels shape:", Y_data.shape)

# "nothing" images contain no hand, so any landmarks found there are false detections.
# The model keeps 29 outputs so class indices still match the labels in asl_tracker.py.
NOTHING_CLASS = 27
keep = Y_data != NOTHING_CLASS
X_data, Y_data = X_data[keep], Y_data[keep]

# Stratify so that every class is represented proportionally in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X_data, Y_data, test_size=0.2, random_state=42, stratify=Y_data
)

# Input: 21 landmarks x 3 coordinates. Output: one probability per class.
# Dropout limits overfitting to the many near-identical images in the dataset.
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(29, activation="softmax")
])

# The sparse loss accepts integer labels, so no one-hot encoding is needed.
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test), 
    epochs=20
)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Final test accuracy: {test_accuracy:.2%}")
print(f"Final test loss: {test_loss:.4f}")

model.save(MODEL_PATH)