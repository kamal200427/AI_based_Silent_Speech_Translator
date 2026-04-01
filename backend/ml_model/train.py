import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Import config
from config import IMG_SIZE, CLASSES

# =========================
# 📁 Load Dataset
# =========================
DATASET_PATH = "ml_model/dataset"

X = []
y = []

print("Loading dataset...")

for label in CLASSES:
    class_path = os.path.join(DATASET_PATH, label)

    if not os.path.exists(class_path):
        continue

    for file in os.listdir(class_path):
        img_path = os.path.join(class_path, file)

        img = cv2.imread(img_path)
        if img is None:
            continue

        # Resize
        img = cv2.resize(img, IMG_SIZE)

        # Normalize
        img = img / 255.0

        X.append(img)
        y.append(CLASSES.index(label))

X = np.array(X)
y = np.array(y)

print("Data loaded:", X.shape)

# =========================
# 🔄 Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert labels to categorical
y_train = to_categorical(y_train, num_classes=len(CLASSES))
y_test = to_categorical(y_test, num_classes=len(CLASSES))

# =========================
# 🧠 Build CNN Model
# =========================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dense(len(CLASSES), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# 🚀 Train Model
# =========================
print("Training model...")

model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

# =========================
# 💾 Save Model
# =========================
model.save("../models/lip_model.h5")

print("Model saved successfully ✅")