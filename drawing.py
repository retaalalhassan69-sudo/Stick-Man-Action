import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Styling for the "Drawing" look
# Cyan face lines, white joints, blue bones
face_spec = mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=1, circle_radius=0)
hand_joint_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
hand_bone_spec = mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=2)

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(refine_face_landmarks=True) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Create a black "paper" for our drawing
        h, w, _ = frame.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Process the AI
        frame = cv2.flip(frame, 1)
        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # 1. Draw the Face Drawing
        if results.face_landmarks:
            mp_drawing.draw_landmarks(
                image=canvas,
                landmark_list=results.face_landmarks,
                connections=mp_holistic.FACEMESH_TESSELATION,
                connection_drawing_spec=face_spec,
                landmark_drawing_spec=None)

        # 2. Draw the Hand Drawings
        for hand_lm in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand_lm:
                mp_drawing.draw_landmarks(
                    image=canvas,
                    landmark_list=hand_lm,
                    connections=mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=hand_joint_spec,
                    connection_drawing_spec=hand_bone_spec)

        cv2.imshow('Cyber Drawing', canvas)
        if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()