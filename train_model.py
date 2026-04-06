import os
import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

DATASET_PATH = "data/archive/asl_dataset/asl_dataset"

data = []
labels = []

print("Extracting landmarks from images...")

for label in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(folder_path):
        continue

    print(f"Processing letter: {label}")

    for img_file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Convert to RGB
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_img)

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            # Flatten all 21 landmarks (x, y, z) into a list of 63 numbers
            row = []
            for lm in landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])
            data.append(row)
            labels.append(label)

print(f"Done! Collected {len(data)} samples")

# Convert to numpy arrays
X = np.array(data)
y = np.array(labels)

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train the model
print("Training model...")
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Save the model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to model.pkl!")