import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load our trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands()

# Open webcam
cap = cv2.VideoCapture(0)

print("Starting live ASL detection... Press Q to quit")

while True:
    success, frame = cap.read()
    if not success:
        print("Can't access webcam!")
        break

    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    predicted_letter = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks on screen
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract 63 numbers from landmarks
            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

            # Feed into model and get prediction
            prediction = model.predict([row])
            predicted_letter = prediction[0].upper()

    # Display the predicted letter on screen
    cv2.putText(
        frame,
        f"Letter: {predicted_letter}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 0),
        3
    )

    cv2.imshow("ASL Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()