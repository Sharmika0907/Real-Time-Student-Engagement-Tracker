# Real-Time Student Engagement Tracker

This project analyzes webcam input to detect facial features and predict student engagement using an LSTM model trained on eye and head pose features.

## How it works:
- Detects face landmarks using dlib
- Extracts eye aspect ratio and gaze features
- Feeds them into a trained LSTM
- Shows "Focused" or "Not Focused" on screen

## Run:
```bash
python main.py
```

Make sure `shape_predictor_68_face_landmarks.dat` is in the root folder.