from flask import Blueprint, request, jsonify
import base64
import numpy as np
import cv2

# Import utility functions
from utils.mediapipe_utils import extract_lips
from utils.inference import predict_text

# Create Blueprint
predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data from frontend
        data = request.json

        if "image" not in data:
            return jsonify({"error": "No image provided"}), 400

        image_data = data["image"]

        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        # Extract lip region using MediaPipe
        lip_region = extract_lips(frame)

        if lip_region is None:
            return jsonify({
                "text": "Face not detected",
                "confidence": 0
            })

        # Predict text using trained model
        text, confidence = predict_text(lip_region)

        return jsonify({
            "text": text,
            "confidence": float(confidence)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500