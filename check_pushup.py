import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import math

# Hàm tính góc 3 điểm
def calculate_angle(a, b, c):
    a = np.array(a)  # Vai
    b = np.array(b)  # Khuỷu tay
    c = np.array(c)  # Cổ tay

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

# Load model
model = load_model("pushup_lstm.h5")

# MediaPipe pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

rep_sequence = []
pushup_count = 0
status = "Up"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = results.pose_landmarks.landmark

        # Lấy các điểm cần thiết (tay trái)
        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        angle = calculate_angle(shoulder, elbow, wrist)

        # Phát hiện rep dựa trên góc khuỷu tay
        if angle < 70 and status == "Up":
            status = "Down"
            rep_sequence = []

        elif angle > 160 and status == "Down":
            status = "Up"
            # Kết thúc 1 rep → đưa qua model
            if len(rep_sequence) > 0:
                X = np.expand_dims(rep_sequence, axis=0)
                pred = model.predict(X)[0][0]
                if pred > 0.5:
                    pushup_count += 1
                    feedback = f"✅ Correct Push-up! Count: {pushup_count}"
                else:
                    feedback = "❌ Incorrect Push-up!"
                cv2.putText(frame, feedback, (50, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 0) if pred > 0.5 else (0, 0, 255), 2)

        # Lưu keypoints cho LSTM (chuẩn hóa theo vai–hông)
        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        torso_len = np.linalg.norm(np.array(shoulder) - np.array(hip)) + 1e-6

        keypoints = np.array([[lm.x, lm.y] for lm in landmarks]).flatten() / torso_len
        rep_sequence.append(keypoints)

        # Hiển thị góc
        cv2.putText(frame, str(int(angle)), (int(elbow[0]*frame.shape[1]), int(elbow[1]*frame.shape[0])),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # Hiển thị số rep
    cv2.putText(frame, f"Push-ups: {pushup_count}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Push-up Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
