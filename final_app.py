import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Smart Face Mask Detector",
    page_icon="😷",
    layout="centered"
)

# ======================================================
# CUSTOM CSS
# ======================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    text-align: center;
    color: #00FFAA;
    font-size: 45px;
}

.stButton>button {
    width: 100%;
    height: 3em;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
    background-color: #00FFAA;
    color: black;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# TITLE
# ======================================================

st.title("😷 Smart Face Mask Detector")

st.write("Real-Time AI Webcam Detection System")

# ======================================================
# LOAD MODEL
# ======================================================

@st.cache_resource
def load_my_model():
    return load_model("mask_detector_model.h5")

model = load_my_model()

labels = ["Mask", "No Mask"]

# ======================================================
# FACE DETECTOR
# ======================================================

face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

# ======================================================
# SESSION STATE
# ======================================================

if "run" not in st.session_state:
    st.session_state.run = False

# ======================================================
# BUTTONS
# ======================================================

col1, col2 = st.columns(2)

with col1:
    if st.button("▶ START DETECTION"):
        st.session_state.run = True

with col2:
    if st.button("⏹ STOP DETECTION"):
        st.session_state.run = False

FRAME_WINDOW = st.image([])

# ======================================================
# WEBCAM LOOP
# ======================================================

if st.session_state.run:

    cap = cv2.VideoCapture(0)

    while st.session_state.run:

        ret, frame = cap.read()

        if not ret:
            st.error("❌ Webcam not detected")
            break

        # Resize for SPEED
        frame = cv2.resize(frame, (640, 480))

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # NO FACE DETECTED
        if len(faces) == 0:

            cv2.putText(
                frame,
                "No Human Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # MULTIPLE FACE DETECTION
        for (x, y, w, h) in faces:

            face = frame[y:y+h, x:x+w]

            face = cv2.resize(face, (100, 100))

            face = face / 255.0

            face = np.reshape(
                face,
                (1, 100, 100, 3)
            )

            # FAST PREDICTION
            prediction = model.predict(
                face,
                verbose=0
            )

            label_index = np.argmax(prediction)

            confidence = np.max(prediction) * 100

            text = f"{labels[label_index]} ({confidence:.1f}%)"

            color = (
                (0, 255, 0)
                if label_index == 0
                else
                (0, 0, 255)
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                frame,
                text,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        FRAME_WINDOW.image(frame)

    cap.release()

else:

    st.info(
        "Click START DETECTION to begin webcam detection"
    )