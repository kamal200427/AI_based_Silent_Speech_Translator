import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Lip landmark indices (important points around mouth)
LIP_LANDMARKS = [
    61, 146, 91, 181, 84, 17, 314, 405,
    321, 375, 291, 308, 324, 318, 402,
    317, 14, 87, 178, 88, 95
]


def extract_lips(frame):
    try:
        # Convert BGR → RGB (MediaPipe uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process frame
        results = face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        h, w, _ = frame.shape

        # Get lip points
        lip_points = []
        for idx in LIP_LANDMARKS:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            lip_points.append((x, y))

        # Convert to numpy array
        lip_points = np.array(lip_points)

        # Get bounding box
        x, y, w_box, h_box = cv2.boundingRect(lip_points)

        # Add padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w_box = w_box + 2 * padding
        h_box = h_box + 2 * padding

        # Crop lip region
        lip_region = frame[y:y + h_box, x:x + w_box]

        # Resize to fixed size
        lip_region = cv2.resize(lip_region, (64, 64))

        return lip_region

    except Exception as e:
        return None