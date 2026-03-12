# 🦺 Real-Time PPE Detection System

Check the Demo here: https://www.linkedin.com/posts/sahan11_safetyabrhelmets-reflectiveabrvests-yolov8s-activity-7416812970858487809-tvv5?utm_source=share&utm_medium=member_desktop&rcm=ACoAAC5RrxEBXlfN-ho-vHGM3Wh1xwtv5SFTTpE

A real-time **Personal Protective Equipment (PPE) monitoring application** built using **YOLOv8, PyQt6, and OpenCV**.  
The system detects whether workers are wearing **safety helmets and reflective vests** from live video streams, uploaded videos, or images.

This project demonstrates the full pipeline of taking a **deep learning model from training to a usable desktop application**, enabling real-time industrial safety monitoring.

---

# 🚀 Project Overview

Industrial environments require strict compliance with safety regulations such as wearing **helmets and reflective vests**. Manual monitoring is inefficient and prone to human error.

This project provides an **AI-powered monitoring tool** that automatically detects PPE compliance in real time.

The system:

- Uses **YOLOv8 object detection** trained on a PPE dataset
- Performs **real-time inference (~30 FPS)** on video streams
- Provides **live counts of detected PPE**
- Runs inside a **desktop GUI built with PyQt6**

The goal was not just to train a model, but to build a **complete, production-style application**.

---

# 🧠 Model Training

The detection model is based on **YOLOv8s** using **Transfer Learning**.

Instead of training from scratch, a pretrained model was fine-tuned on a PPE dataset.

### Dataset
- ~10,500 images
- Annotated classes:
  - Safety Helmet
  - Reflective Jacket

### Training Setup

- Model: **YOLOv8s**
- Training epochs: **30**
- Hardware: **Local GPU**

### Model Performance

| Metric | Score |
|------|------|
| mAP50 | **0.96** |
| mAP50-95 | **0.77** |

This indicates strong detection performance and reliable localization.

---

# 🏗 System Architecture

The project consists of two main components:

### 1️⃣ Inference Engine

Responsible for loading the trained model and performing predictions.

**File:** `ppe_engine.py`

Responsibilities:
- Load YOLO model
- Run inference
- Extract detection counts
- Generate annotated frames

Main class:

```python
PFEDetector
