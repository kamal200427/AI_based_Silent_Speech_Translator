import cv2
import numpy as np
from config import IMG_SIZE, SEQUENCE_LENGTH


# =========================
# 🔹 Preprocess Single Frame
# =========================
def preprocess_frame(frame):
    """
    Resize and normalize a single frame
    """
    # Resize image
    frame = cv2.resize(frame, IMG_SIZE)

    # Normalize pixel values (0–255 → 0–1)
    frame = frame / 255.0

    return frame


# =========================
# 🔹 Preprocess Sequence of Frames
# =========================
def preprocess_sequence(frames):
    """
    Convert list of frames into model-ready sequence
    """
    processed_frames = []

    for frame in frames:
        processed = preprocess_frame(frame)
        processed_frames.append(processed)

    # Convert to numpy array
    processed_frames = np.array(processed_frames)

    # Pad or trim to fixed sequence length
    if len(processed_frames) < SEQUENCE_LENGTH:
        padding = SEQUENCE_LENGTH - len(processed_frames)
        processed_frames = np.pad(
            processed_frames,
            ((0, padding), (0, 0), (0, 0), (0, 0)),
            mode='constant'
        )
    else:
        processed_frames = processed_frames[:SEQUENCE_LENGTH]

    return processed_frames


# =========================
# 🔹 Label Encoding
# =========================
def encode_label(label, classes):
    """
    Convert text label → index
    """
    return classes.index(label)


def decode_prediction(prediction, classes):
    """
    Convert prediction → text label
    """
    index = np.argmax(prediction)
    return classes[index]