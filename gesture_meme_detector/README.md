# 🎮 Gesture Meme Detector

A real-time webcam application that detects hand gestures and displays a matching meme image. Built with **Python**, **OpenCV**, and **MediaPipe**.

---

## 📖 Project Description

The **Gesture Meme Detector** uses your webcam to detect hand gestures in real time. When you make a specific gesture, the program shows a funny meme image next to the camera feed. It combines **Computer Vision** and **Machine Learning** in a fun, beginner-friendly way.

### Supported Gestures

| Gesture | Meme |
|---------|------|
| ✌️ Peace sign (2 fingers up) | Hamster meme |
| ☝️ Finger near mouth / pointing up near face | Cristiano meme |
| 🙌 Hands near head (hand raised high) | Sonic meme |
| 🖐️ Open hand (all 5 fingers up) | Cat meme |
| ❌ No gesture detected | Default image |

---

## 🧠 How It Works

1. **Webcam Capture**: OpenCV (`cv2.VideoCapture`) captures live video from your webcam.
2. **Hand Detection**: MediaPipe Hands, a **pre-trained machine learning model** developed by Google, detects **21 hand landmarks** (finger tips, knuckles, wrist, etc.) on your hand.
3. **Gesture Classification**: Python **rule-based logic** (using `if/else` statements) analyzes the positions of the 21 landmarks to determine which gesture you're making.
4. **Meme Display**: Based on the detected gesture, the matching meme image is loaded and displayed side by side with the webcam feed.

### Architecture Flow

```
Webcam → OpenCV → MediaPipe (ML Model) → 21 Hand Landmarks → Rule-Based Gesture Detection → Meme Display
```

---

## 🤖 Why This is Computer Vision + Machine Learning

This project uses **two types of AI techniques**:

1. **Machine Learning (MediaPipe)**:
   - MediaPipe Hands uses a **pre-trained deep learning model** (trained by Google on thousands of hand images) to detect and locate 21 specific points on a hand.
   - We do NOT train this model ourselves — we use it as-is.

2. **Computer Vision (OpenCV)**:
   - OpenCV handles the video capture, image processing, drawing landmarks, and displaying results.
   - This is traditional computer vision — working with pixels, images, and video frames.

3. **Rule-Based Logic (Python)**:
   - The gesture classification uses simple Python `if/else` rules.
   - For example: "If only the index and middle fingers are up → it's a peace sign."
   - This is NOT machine learning — it's human-written logic applied to the ML model's output.

---

## 🛠️ Installation Steps

### 1. Make sure you have Python installed

```bash
python --version
```

You need Python 3.8 or higher.

### 2. Navigate to the project folder

```bash
cd gesture_meme_detector
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

This installs:
- `opencv-python` — for webcam and image processing
- `mediapipe` — for hand landmark detection (pre-trained ML model)
- `numpy` — for numerical operations

### 4. Add meme images

Make sure the `images/` folder contains these files:
- `hamster.jpg`
- `cristiano.png`
- `sonic.jpg`
- `cat.jpg`
- `default.jpg`

> **Note:** Sample images are already included in the project!

---

## ▶️ How to Run

```bash
python main.py
```

- The webcam will open in a window.
- Show your hand to the camera and make a gesture.
- The matching meme will appear next to the webcam feed.
- Press **'q'** to quit the application.

---

## 🎤 Short Presentation Script

> "This project is a **Gesture Meme Detector**. It uses **OpenCV** to capture video from the webcam and **MediaPipe Hands**, a **pre-trained machine learning model**, to detect **21 hand landmarks**. After detecting the hand landmarks, **Python rule-based logic** checks the gesture and displays a matching meme image. This project combines **Computer Vision**, **Machine Learning**, and **Python application logic**."

---

## 📁 Project Structure

```
gesture_meme_detector/
│
├── main.py              # Main application code
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── images/              # Meme images folder
    ├── hamster.jpg       # Peace sign ✌️ meme
    ├── cristiano.png     # Finger near mouth meme
    ├── sonic.jpg         # Hands near head meme
    ├── cat.jpg           # Open hand 🖐️ meme
    └── default.jpg       # No gesture detected image
```

---

## 📚 Technologies Used

- **Python 3** — Programming language
- **OpenCV** — Computer vision library for webcam and image handling
- **MediaPipe** — Google's ML framework with pre-trained hand detection model
- **NumPy** — Numerical computing library

---

## 👨‍💻 Author

Created as a Computer Vision + Machine Learning demonstration project.
