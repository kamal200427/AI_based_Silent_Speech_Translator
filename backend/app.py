from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import base64

# Import your modules
from utils.mediapipe_utils import extract_lips
from utils.inference import predict_text

app = Flask(__name__)
CORS(app)  # Allow frontend (React) to connect

# Load model once (global)
MODEL_PATH = "models/lip_model.h5"


@app.route("/")
def home():
    return "SpeechX Backend Running 🚀"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Get base64 image from frontend
        image_data = data["image"]

        # Decode base64 → image
        image_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Extract lips using MediaPipe
        lip_region = extract_lips(frame)

        if lip_region is None:
            return jsonify({
                "text": "Face not detected",
                "confidence": 0
            })

        # Predict using trained model
        text, confidence = predict_text(lip_region)

        return jsonify({
            "text": text,
            "confidence": float(confidence)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)