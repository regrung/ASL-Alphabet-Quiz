"""Interactive ASL alphabet practice game.

Shows a letter for the player to sign, reads their hand from the webcam, and
moves on once the sign is recognized. MediaPipe extracts hand landmarks from
each frame and a Keras model trained by training/train_model.py classifies them.

Loads its models from models/ and its sound and pictures from assets/. Windows
only: it relies on DirectShow, winsound, the Win32 API and the Segoe UI fonts.

Usage:
    python asl_tracker.py

Press D or close the window to quit.
"""

import ctypes
import cv2 as cv
import mediapipe as mp
import numpy as np
import tensorflow as tf
import random
import winsound
from pathlib import Path

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# Resolved from this file so the game can be started from any directory.
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
ASSETS_DIR = PROJECT_DIR / "assets"

# ---------- Camera and models ----------
capture = cv.VideoCapture(0, cv.CAP_DSHOW)

model = tf.keras.models.load_model(MODELS_DIR / "asl_tracker_lm.keras")

# Must use the same model file and settings as training/get_data.py so that live landmarks
# match the data the classifier was trained on.
with open(MODELS_DIR / "hand_landmarker.task", "rb") as f:
    model_bytes = f.read()

hands = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
)

# Index order must match the class indices assigned in training/get_data.py.
labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space"]
# Subset of letters used in the game.
valid_labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "O", "P", "Q", "R", "V", "W", "Y"]

def predict_letter(landmarks):
    """Classify a set of hand landmarks.

    Args:
        landmarks: Array of shape (1, 63) holding the x, y and z values of the
            21 hand landmarks, or None if no hand was detected.

    Returns:
        The predicted label, or None if landmarks is None.
    """
    if landmarks is not None:
        prediction = model.predict(landmarks)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)
        print("Confidence: " + str(confidence))

        return labels[predicted_class]
    else:
        print("No hand detected in image")

def play_sound(file):
    """Play a WAV file without blocking the video loop.

    A new call interrupts any sound still playing, so answers given in quick
    succession each get their own sound.

    Args:
        file: Path to the WAV file.
    """
    winsound.PlaySound(str(file), winsound.SND_FILENAME | winsound.SND_ASYNC)

# ---------- Window layout ----------
WINDOW_NAME = "ASL Tracker"

# Work in physical pixels; otherwise Windows display scaling blurs the window and
# throws off its centering.
ctypes.windll.shcore.SetProcessDpiAwareness(2)
SCREEN_W = ctypes.windll.user32.GetSystemMetrics(0)
SCREEN_H = ctypes.windll.user32.GetSystemMetrics(1)

# A 4:3 camera area plus the sidebar gives a 16:9 window, sized to fit the screen.
WINDOW_H = int(min(SCREEN_H * 0.8, SCREEN_W * 0.9 * 9 / 16))
CAMERA_W = WINDOW_H * 4 // 3
SIDEBAR_W = WINDOW_H * 4 // 9

BACKGROUND = "#171a21"
PANEL = "#232833"
TEXT = "#f4f6fa"
MUTED = "#98a2b3"
ACCENT = "#4ade9c"

# Sidebar coordinates are written for a 384x864 design. It is drawn at double size
# and then downsampled to smooth the edges of text and rounded corners.
SIDEBAR_SCALE = WINDOW_H / 864 * 2

def px(value):
    """Convert a sidebar design coordinate to drawing pixels."""
    return round(value * SIDEBAR_SCALE)

def load_font(file_name, size):
    """Load a Windows font at a size given in sidebar design units."""
    return ImageFont.truetype("C:/Windows/Fonts/" + file_name, px(size))

FONT_LABEL = load_font("segoeuib.ttf", 17)
FONT_BODY = load_font("segoeui.ttf", 18)
FONT_SCORE = load_font("segoeuib.ttf", 64)
FONT_LETTER = load_font("segoeuib.ttf", 170)

# Loaded once at startup to avoid reading from disk during the video loop.
letter_images = {
    letter: Image.open(ASSETS_DIR / "letters" / (letter + ".png")).convert("RGB").resize((px(312), px(208)))
    for letter in valid_labels
}

def draw_sidebar(letter, hint_progress, score, total):
    """Render the sidebar with the target letter, picture hint and score.

    Args:
        letter: The letter the player should sign.
        hint_progress: Progress towards revealing the picture, from 0 to 1. The
            picture replaces the progress bar at 1.
        score: Number of letters completed without the hint.
        total: Number of letters completed.

    Returns:
        A BGR image of shape (WINDOW_H, SIDEBAR_W, 3).
    """
    image = Image.new("RGB", (SIDEBAR_W * 2, WINDOW_H * 2), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def panel(top, bottom, color=PANEL):
        """Draw a full-width rounded panel between two vertical positions."""
        draw.rounded_rectangle((px(24), px(top), px(360), px(bottom)), px(18), fill=color)

    def text(y, value, font, color):
        """Draw horizontally centered text at a vertical position."""
        draw.text((px(192), px(y)), value, font=font, fill=color, anchor="mm")

    panel(24, 304)
    text(56, "SHOW THIS LETTER", FONT_LABEL, MUTED)
    text(180, letter, FONT_LETTER, ACCENT)

    if hint_progress >= 1:
        panel(328, 584, "white")
        image.paste(letter_images[letter], (px(36), px(352)))
    else:
        panel(328, 584)
        text(432, "Picture hint coming up", FONT_BODY, MUTED)
        draw.rounded_rectangle((px(72), px(464), px(312), px(472)), px(4), fill=BACKGROUND)
        if hint_progress > 0:
            right = 72 + max(8, 240 * hint_progress)
            draw.rounded_rectangle((px(72), px(464), px(right), px(472)), px(4), fill=ACCENT)

    panel(608, 792)
    text(640, "SCORE", FONT_LABEL, MUTED)
    text(714, str(score) + " / " + str(total), FONT_SCORE, TEXT)

    text(828, "Press D to quit", FONT_BODY, MUTED)

    image = image.resize((SIDEBAR_W, WINDOW_H), Image.Resampling.LANCZOS)
    return cv.cvtColor(np.array(image), cv.COLOR_RGB2BGR)

def fit_camera(frame):
    """Scale a frame to fill the camera area without distorting it.

    Args:
        frame: BGR webcam frame of any size.

    Returns:
        A BGR image of shape (WINDOW_H, CAMERA_W, 3), center-cropped if the
        frame's aspect ratio differs from the camera area's.
    """
    h, w = frame.shape[:2]
    scale = max(CAMERA_W / w, WINDOW_H / h)
    resized = cv.resize(frame, (max(CAMERA_W, round(w * scale)), max(WINDOW_H, round(h * scale))))
    x = (resized.shape[1] - CAMERA_W) // 2
    y = (resized.shape[0] - WINDOW_H) // 2
    return resized[y: y + WINDOW_H, x: x + CAMERA_W]

# ---------- Game state ----------
previous_frame_letter = "None"
consecutive_letters = 0

# Frames spent on the current letter, and the limit after which the hint is shown.
incorrect_frames = 0

frames_to_check = 100

all_valid_labels = valid_labels.copy()
random.shuffle(valid_labels)
letter_to_show = valid_labels[0]

# total_wrong counts letters that needed the hint; they are deducted from the score.
total_correct = 0
total_wrong = 0
total = 0

sidebar = None
sidebar_state = None

# The vertical offset leaves room for the title bar and taskbar.
cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
cv.moveWindow(WINDOW_NAME, (SCREEN_W - CAMERA_W - SIDEBAR_W) // 2, (SCREEN_H - WINDOW_H) // 2 - 30)

# ---------- Main loop ----------
while True:
    success, frame = capture.read()
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame))

    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            landmarks = []
            for lm in hand_landmarks:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks).reshape(1, -1)

            predicted_letter = predict_letter(landmarks)

            print("Predicted letter: " + predicted_letter)
            # Require a run of matching predictions so that brief misreadings and
            # transitions between signs are not accepted as answers.
            if predicted_letter == previous_frame_letter:
                consecutive_letters += 1

                if consecutive_letters >= 10:
                    if predicted_letter == letter_to_show:
                        if incorrect_frames >= frames_to_check:
                            total_wrong += 1

                        valid_labels.pop(0)
                        if not valid_labels:  # Round complete: reshuffle and continue.
                            valid_labels = all_valid_labels.copy()
                            random.shuffle(valid_labels)
                        total += 1
                        total_correct += 1
                        incorrect_frames = 0
                        consecutive_letters = 0
                        letter_to_show = valid_labels[0]
                        play_sound(ASSETS_DIR / "ding.wav")
            else:
                consecutive_letters = 0
                previous_frame_letter = predicted_letter

    incorrect_frames += 1

    # Rendering the sidebar is slow enough to affect the frame rate, so progress is
    # rounded down to 5% steps and the sidebar is redrawn only when its contents change.
    hint_progress = min(incorrect_frames * 20 // frames_to_check, 20) / 20
    state = (letter_to_show, hint_progress, total_correct - total_wrong, total)
    if state != sidebar_state:
        sidebar = draw_sidebar(*state)
        sidebar_state = state

    cv.imshow(WINDOW_NAME, np.hstack([fit_camera(frame), sidebar]))

    if cv.waitKey(1) & 0xFF==ord('d'):
        break

    # imshow would reopen a closed window, so exit when the user closes it.
    if cv.getWindowProperty(WINDOW_NAME, cv.WND_PROP_VISIBLE) < 1:
        break

capture.release()
hands.close()
cv.destroyAllWindows()
