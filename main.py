import cv2
import numpy as np
from keras.models import load_model
from utils.face_landmarks import get_landmarks
from utils.gaze_tracking import get_eye_aspect_ratio

model = load_model("model/engagement_lstm_model.h5")

cap = cv2.VideoCapture(0)
sequence = []
SEQ_LEN = 10

def extract_features(landmarks):
    left_eye = [landmarks[i] for i in [36, 37, 38, 39, 40, 41]]
    right_eye = [landmarks[i] for i in [42, 43, 44, 45, 46, 47]]
    ear_left = get_eye_aspect_ratio(left_eye)
    ear_right = get_eye_aspect_ratio(right_eye)
    return [ear_left, ear_right]

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    landmarks = get_landmarks(gray)

    if landmarks:
        features = extract_features(landmarks)
        sequence.append(features)
        if len(sequence) == SEQ_LEN:
            input_data = np.array(sequence).reshape(1, SEQ_LEN, len(features))
            prediction = model.predict(input_data)
            label = "Focused" if prediction > 0.5 else "Not Focused"
            cv2.putText(frame, f"Engagement: {label}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            sequence.pop(0)

    cv2.imshow("Engagement Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()