import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Import config
from config import MODEL_PATH, IMG_SIZE, CLASSES

# =========================
# 🔹 Load Model (only once)
# =========================
model = load_model(MODEL_PATH)


# =========================
# 🔹 Preprocess Lip Image
# =========================
def preprocess_frame(frame):
    # Resize image
    frame = cv2.resize(frame, IMG_SIZE)

    # Normalize pixel values (0–255 → 0–1)
    frame = frame / 255.0

    return frame


# =========================
# 🔹 Predict Function
# =========================
def predict_text(lip_region):
    try:
        # Preprocess image
        processed = preprocess_frame(lip_region)

        # Add batch dimension → (1, 64, 64, 3)
        processed = np.expand_dims(processed, axis=0)

        # Predict using model
        predictions = model.predict(processed)

        # Get highest probability index
        predicted_index = np.argmax(predictions)

        # Get corresponding word
        predicted_text = CLASSES[predicted_index]

        # Confidence score
        confidence = float(np.max(predictions))

        return predicted_text, confidence

    except Exception as e:
        return "Error", 0.0