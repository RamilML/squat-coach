import cv2
import mediapipe as mp
import csv
import time
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from geometry import get_angle




camera = cv2.VideoCapture(1)

options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/pose_landmarker_full.task"),
    running_mode=vision.RunningMode.VIDEO,
)
model = vision.PoseLandmarker.create_from_options(options)
time_ms = 0

count = 0
stage = 'up'
rows = []
start = time.time()
while True:
    
    ok, frame = camera.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    time_ms += 33
    result = model.detect_for_video(image, time_ms)
    if result.pose_landmarks:              # человек найден?
        height, width = frame.shape[:2]
        for point in result.pose_landmarks[0]:
            x = int(point.x * width)
            y = int(point.y * height)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
        points = result.pose_landmarks[0]
        shoulder = np.array([points[11].x * width, points[11].y * height])
        hip = np.array([points[23].x * width, points[23].y * height])
        knee = np.array([points[25].x * width, points[25].y * height])
        ankle = np.array([points[27].x * width, points[27].y * height])
        if points[25].visibility > 0.5 and points[27].visibility > 0.5:
            rows.append([time.time() - start, count, shoulder[0], shoulder[1], hip[0], hip[1], knee[0], knee[1], ankle[0], ankle[1]])
            angle = get_angle(hip, knee, ankle)
            if stage == "up" and angle < 60:
                stage = 'down'
            elif stage == 'down' and angle > 160:  # были внизу и выпрямились
                stage = 'up'
                count +=1
            cv2.putText(frame, f"{angle:.0f}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
    cv2.putText(frame, f"Count: {count}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    cv2.imshow("Coach", frame)
    key = cv2.waitKey(1)
    if key == ord("q"):
        break
camera.release()
cv2.destroyAllWindows()
# with open("data/raw/lean_01.csv", "w", newline="") as file:
#     writer = csv.writer(file)
#     writer.writerow(["time", "count", "shoulder_x", "shoulder_y", "hip_x", "hip_y",
#                      "knee_x", "knee_y", "ankle_x", "ankle_y"])
#     writer.writerows(rows)