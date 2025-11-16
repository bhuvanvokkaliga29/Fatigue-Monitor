# 🧠 AI Fatigue Monitor 
A lightweight **refreshment project** that monitors a user's alertness during study/work sessions using the webcam.  
It detects **drowsiness, yawning, head tilt, and hand-on-face posture** and provides **voice + beep alerts** to help maintain focus.

---
Demo viedo link : https://youtu.be/TU1SvzB2lVE?si=1S0zByWUo0vq-iF6
---

## ✨ Key Features
- 👁️ **Drowsiness detection (EAR)**
- 🥱 **Yawn detection (MAR)**
- 📉 **Head tilt detection**
- ✋ **Hand-on-face alert (after 4s)**
- 🔊 **Voice alerts with polite “sir” motivation**
- 🔔 **Double-beep alarm (non-blocking)**
- 📊 **Real-time Focus Score + Emoji**
- 💾 **User-based CSV + TXT log files**
- 🎥 **Selfie-style camera view (1280×720, flipped)**

> Built for motivation and fun — *not a clinical/medical tool*.

---

## 🛠️ Tech Stack
| Library | Purpose |
|---------|---------|
| OpenCV | Camera stream + visualization |
| MediaPipe | Face mesh & hand tracking |
| NumPy | EAR & MAR calculations |
| Matplotlib | Graph after session |
| Pyttsx3 | Offline text-to-speech |
| Winsound | Beep alerts (Windows) |

### Installation
```bash
pip install opencv-python mediapipe numpy matplotlib pyttsx3
