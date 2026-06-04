import cv2
import streamlit as st
import pandas as pd
import numpy as np
from deepface import DeepFace

st.set_page_config(page_title="AI Emotion Analytics", layout="wide")
st.title("Real-Time AI Emotion Analytics Dashboard")
st.write("Click **Start Camera** to begin live emotion detection.")

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


# UI layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Video Feed")
    video_placeholder = st.empty()

with col2:
    st.subheader("Emotion Confidence Levels")
    chart_placeholder = st.empty()
    st.subheader("Dominant Emotion")
    emotion_placeholder = st.empty()


# Session state to control the camera loop
if "running" not in st.session_state:
    st.session_state.running = False

start_btn = st.button("Start Camera", disabled=st.session_state.running)
stop_btn  = st.button("Stop Camera",  disabled=not st.session_state.running)

if start_btn:
    st.session_state.running = True
    st.rerun()

if stop_btn:
    st.session_state.running = False
    st.rerun()


# Main capture and analysis loop
if st.session_state.running:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open webcam. Make sure it is connected and not in use.")
        st.session_state.running = False
    else:
        frame_count = 0

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to grab frame.")
                break

            frame_count += 1
            dominant_emotion = "detecting..."
            scores = {e: 0.0 for e in EMOTIONS}

            # run deepface every 3 frames to reduce CPU load
            if frame_count % 3 == 0:
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True
                    )

                    face = results[0]
                    dominant_emotion = face["dominant_emotion"]
                    scores = face["emotion"]

                    # draw bounding box around detected face
                    region = face["region"]
                    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        dominant_emotion.upper(),
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )

                except Exception:
                    cv2.putText(
                        frame,
                        "No face detected",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

            # convert BGR to RGB for Streamlit display
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # update the bar chart with emotion scores
            df = pd.DataFrame({
                "Emotion": [e.capitalize() for e in scores.keys()],
                "Confidence (%)": [round(v, 2) for v in scores.values()]
            }).set_index("Emotion")

            chart_placeholder.bar_chart(df)
            emotion_placeholder.markdown(f"### {dominant_emotion.capitalize()} 😐")

        cap.release()
