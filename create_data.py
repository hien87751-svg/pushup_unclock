import os
import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def extract_sequence(video_path, seq_length=30):
    cap = cv2.VideoCapture(video_path)
    pose = mp_pose.Pose(min_detection_confidence=0.5)
    seq = []

    while len(seq) < seq_length:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(frame)
        if res.pose_landmarks:
            kp = []
            for lm in res.pose_landmarks.landmark:
                kp.extend([lm.x, lm.y, lm.z])
            seq.append(kp)
    cap.release()
    pose.close()

    # Padding nếu video ngắn hơn seq_length
    if len(seq) < seq_length:
        while len(seq) < seq_length:
            seq.append([0.0] * (33 * 3))  # 33 landmarks * (x,y,z)
    return np.array(seq)


def load_dataset(base_dir="video", seq_length=30):
    X, y = [], []
    # ánh xạ nhãn: 0 = Correct, 1 = Wrong
    mapping = {
        "Correct sequence": 0,
        "Wrong sequence": 1
    }

    for class_folder, label in mapping.items():
        folder = os.path.join(base_dir, class_folder)
        for f in os.listdir(folder):
            if f.endswith((".mp4", ".avi")):
                video_path = os.path.join(folder, f)
                seq = extract_sequence(video_path, seq_length)
                X.append(seq)
                y.append(label)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = load_dataset()
    print("Dataset shape:", X.shape, y.shape)
    np.save("X.npy", X)
    np.save("y.npy", y)
    print("✅ Saved X.npy and y.npy")
