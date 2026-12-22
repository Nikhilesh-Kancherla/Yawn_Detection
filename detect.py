
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. LOAD CNN MODEL
# ==========================================

MODEL_PATH = "yawn_cnn_model.keras"
LANDMARKER_PATH = "face_landmarker.task"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("CNN model loaded successfully!")


# ==========================================
# 2. INITIALIZE MEDIAPIPE FACE LANDMARKER
# ==========================================

BaseOptions = python.BaseOptions

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=LANDMARKER_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

face_landmarker = vision.FaceLandmarker.create_from_options(
    options
)

print("MediaPipe Face Landmarker initialized!")


# ==========================================
# 3. MOUTH LANDMARK INDICES
# ==========================================

MOUTH_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269,
    270, 409, 291, 375, 321, 405, 314,
    17, 84, 181, 91, 146
]


# ==========================================
# 4. INITIALIZE WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot access webcam!")

    face_landmarker.close()

    exit()


IMG_SIZE = 128

predictions = deque(maxlen=7)

start_time = time.monotonic()


# ==========================================
# 5. REAL-TIME DETECTION
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam!")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Timestamp in milliseconds
    timestamp_ms = int(
        (time.monotonic() - start_time) * 1000
    )

    # Face landmark detection
    results = face_landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )


    # ======================================
    # 6. FACE DETECTION
    # ======================================

    if results.face_landmarks:

        landmarks = results.face_landmarks[0]

        points = []

        for idx in MOUTH_INDICES:

            px = int(landmarks[idx].x * w)
            py = int(landmarks[idx].y * h)

            points.append([px, py])

        points = np.array(points)

        # Bounding box
        x_min = np.min(points[:, 0])
        x_max = np.max(points[:, 0])

        y_min = np.min(points[:, 1])
        y_max = np.max(points[:, 1])


        # ==================================
        # 7. MOUTH CROPPING
        # ==================================

        margin_x = int(
            (x_max - x_min) * 0.15
        )

        margin_y = int(
            (y_max - y_min) * 0.25
        )

        x1 = max(0, x_min - margin_x)
        x2 = min(w, x_max + margin_x)

        y1 = max(0, y_min - margin_y)
        y2 = min(h, y_max + margin_y)

        mouth = frame[y1:y2, x1:x2]


        if mouth.size > 0:

            # ==================================
            # 8. CNN PREPROCESSING
            # ==================================

            mouth_rgb = cv2.cvtColor(
                mouth,
                cv2.COLOR_BGR2RGB
            )

            resized = cv2.resize(
                mouth_rgb,
                (IMG_SIZE, IMG_SIZE)
            )

            normalized = (
                resized.astype(np.float32) / 255.0
            )

            input_image = np.expand_dims(
                normalized,
                axis=0
            )


            # ==================================
            # 9. CNN PREDICTION
            # ==================================

            probability = float(
                model.predict(
                    input_image,
                    verbose=0
                )[0][0]
            )

            prediction = (
                1 if probability >= 0.5 else 0
            )

            predictions.append(prediction)


            # ==================================
            # 10. MAJORITY VOTING
            # ==================================

            final_prediction = (
                1 if sum(predictions) > len(predictions) / 2
                else 0
            )


            # ==================================
            # 11. DISPLAY RESULT
            # ==================================

            if final_prediction == 1:

                label = "YAWNING"
                color = (0, 0, 255)

            else:

                label = "NO YAWNING"
                color = (0, 255, 0)

            confidence = (
                probability * 100
                if final_prediction == 1
                else (1 - probability) * 100
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(30, y1 - 35)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}%",
                (x1, max(55, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )


            # ==================================
            # 12. DISPLAY CNN INPUT
            # ==================================

            preview = cv2.resize(
                resized,
                (320, 320),
                interpolation=cv2.INTER_NEAREST
            )

            preview = cv2.cvtColor(
                preview,
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(
                "CNN Input - Mouth",
                preview
            )


    else:

        predictions.clear()

        cv2.putText(
            frame,
            "Face Not Detected",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ==========================================
    # 13. DISPLAY WEBCAM
    # ==========================================

    cv2.imshow(
        "CNN Based Yawning Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# 14. RELEASE RESOURCES
# ==========================================

cap.release()

face_landmarker.close()

cv2.destroyAllWindows()

print("Yawning detection stopped!")
