# 🛡️ Fake Photo Detector

> A lightweight AI-powered anti-spoofing system that distinguishes **real photographs** from **screen recapture (presentation) attacks** using classical computer vision techniques.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Overview

Fake Photo Detector is a computer vision application developed to identify whether an uploaded image or webcam capture is a **genuine live photograph** or a **screen recapture attack**.

Instead of relying on heavy deep learning models, this project uses efficient texture and frequency-domain analysis to achieve fast inference with minimal computational overhead.

The application provides:

- ✅ Live webcam verification
- ✅ Image upload support
- ✅ Fraud probability score
- ✅ Real-time liveness prediction
- ✅ Fast processing with low latency

---

## ✨ Features

- 📷 Live webcam detection
- 🖼 Upload image for verification
- 🔍 Detect screen recapture attacks
- ⚡ Fast image processing
- 📊 Fraud probability estimation
- 💻 Clean and responsive web interface

---

## 🧠 Detection Pipeline

The system extracts handcrafted image features and evaluates them to determine image authenticity.

### Algorithms Used

- **Bilateral Local Binary Pattern (LBP)**
  - Captures local texture information.
  - Detects texture inconsistencies commonly found in recaptured images.

- **Laplacian Fast Fourier Transform (FFT)**
  - Performs frequency-domain analysis.
  - Identifies screen artifacts such as moiré patterns and display noise.

These complementary features are combined to classify images as:

- ✅ Real Photograph
- ❌ Screen Recapture / Presentation Attack

---

## 🖥️ Project Demo

### Home Interface

- Upload an image
- Capture using webcam
- View fraud probability
- Get liveness confirmation instantly

---

## 📂 Project Structure

```
Fake-Photo-Detector/
│
├── app.py
├── predict.py
├── evaluate_model.py
├── live_demo_opencv.py
├── index.html
│
├── captured/
├── real/
├── screen/
│
└── __pycache__/
```

---

## ⚙️ Tech Stack

- Python
- OpenCV
- NumPy
- Flask
- HTML5
- CSS3
- JavaScript

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/HarrshGoswami/Fake-Photo-Detector.git
```

Move into the project

```bash
cd Fake-Photo-Detector
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://localhost:5000
```

---

## 📊 Output

The application displays

- Liveness Status
- Fraud Probability
- Processing Latency
- Evaluation Status

Example

```
Liveness Confirmed (Real)

Fraud Probability:
0.00

Status:
Evaluation Finished
```

---

## 🎯 Applications

- Face Verification
- eKYC Systems
- Identity Authentication
- Banking Security
- Presentation Attack Detection
- Access Control Systems

---

## 🔮 Future Improvements

- Deep Learning-based Anti-Spoofing
- Mobile Device Support
- Face Recognition Integration
- Video Liveness Detection
- CNN/Transformer Models
- Cloud Deployment

---

## 👨‍💻 Author

**Harsh Goswami**

B.Tech Computer Science (Artificial Intelligence)

GitHub: https://github.com/HarrshGoswami

LinkedIn: https://www.linkedin.com/in/harsh-goswami-6168a5229/

---

## ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.

It helps others discover the project and motivates future improvements.
