import os

# Base directory of backend
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# 📁 Paths Configuration
# =========================

# Model path
MODEL_PATH = os.path.join(BASE_DIR, "models", "lip_model.h5")

# Data folder
DATA_PATH = os.path.join(BASE_DIR, "data")

# =========================
# 🧠 Model Parameters
# =========================

# Image size for model input
IMG_SIZE = (64, 64)

# Sequence length (number of frames)
SEQUENCE_LENGTH = 20

# Classes (words your model can predict)
CLASSES = [
    "HELLO",
    "YES",
    "NO",
    "THANK YOU",
    "PLEASE"
]

# =========================
# ⚙️ App Configuration
# =========================

DEBUG = True

# API settings
HOST = "127.0.0.1"
PORT = 5000

# =========================
# 🎥 MediaPipe Settings
# =========================

# Face detection confidence
MIN_DETECTION_CONFIDENCE = 0.5

# Tracking confidence
MIN_TRACKING_CONFIDENCE = 0.5