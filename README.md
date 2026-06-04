# 😀 Real-Time Emotion Analytics Dashboard

A real-time facial-emotion detection dashboard. It reads your webcam, detects the
dominant emotion on your face frame-by-frame, and visualizes the confidence levels
for each emotion live in the browser.

Built with **DeepFace** for emotion recognition, **OpenCV** for the webcam feed, and
**Streamlit** for the interactive dashboard.

---

## ✨ Features
- Live webcam video feed with a bounding box drawn around the detected face.
- Real-time classification across 7 emotions: angry, disgust, fear, happy, sad,
  surprise, and neutral.
- A live bar chart of confidence (%) for every emotion.
- The current **dominant emotion** displayed prominently.
- Analysis runs every few frames to keep CPU usage reasonable.

---

## 🛠️ Tech Stack
| Component | Technology |
|-----------|-----------|
| Emotion recognition | DeepFace (TensorFlow / tf-keras) |
| Computer vision | OpenCV |
| Dashboard UI | Streamlit |
| Data | Pandas, NumPy |

---

## 🚀 Setup & Run

### 1. (Recommended) Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the dashboard
```bash
streamlit run app.py
```

Then click **Start Camera** in the browser to begin live emotion detection.

> 📷 Requires a working webcam. On first run, DeepFace downloads its pretrained
> model weights automatically, so give it a moment.
