# ASL Alphabet Quiz

Practice the American Sign Language alphabet with your webcam. The game shows a
letter, watches your hand, and moves on when you sign it correctly.

![ASL Alphabet Quiz showing a hand signing B beside the target letter, hint picture and score](assets/screenshot.png)

- Recognizes signs live using MediaPipe hand landmarks and a small neural network
- Shows a picture of the sign if you need a hint
- Keeps score: letters solved after the hint appears don't add to it

The quiz covers 18 letters: A-I, K, L, O-R, V, W and Y.

## Requirements

- Windows (the game uses Windows-only camera, sound and font features)
- Python 3.12
- A webcam

## Setup

```powershell
git clone https://github.com/regrung/ASL-Alphabet-Quiz.git
cd ASL-Alphabet-Quiz
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Play

```powershell
.venv\Scripts\python.exe asl_tracker.py
```

Hold the sign for the letter shown until you hear the ding. Press `D` or close
the window to quit.

## Train the model (optional)

A trained model is included, so this is only needed if you want to change it.

1. Extract hand landmarks from the
   [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet).
   The dataset is downloaded automatically.

   ```powershell
   .venv\Scripts\python.exe training\get_data.py
   ```

2. Train the classifier. This overwrites `models/asl_tracker_lm.keras`.

   ```powershell
   .venv\Scripts\python.exe training\train_model.py
   ```

## Project structure

```
asl_tracker.py             The game
training/get_data.py       Extracts hand landmarks from the dataset
training/train_model.py    Trains the letter classifier
models/                    Trained classifier and MediaPipe hand model
assets/                    Sound and letter pictures
data/                      Extracted landmarks (generated, not in Git)
```
