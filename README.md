# 🧠 Deep Learning Image Classification

<div align="center">

### 🚀 Image Classification using Custom CNN & Transfer Learning

Built with **TensorFlow**, **Keras**, and **Flask**

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?style=for-the-badge&logo=flask)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## 📌 Overview

This project is a **Deep Learning Image Classification System** that classifies images using both:

- 🧠 Custom Convolutional Neural Network (CNN)
- ⚡ Transfer Learning

The project includes complete data preprocessing, model training, evaluation, visualization of results, and a Flask web application for real-time predictions.

---

## ✨ Features

- 📂 Image preprocessing
- 🖼️ Data augmentation
- 🧠 Custom CNN model
- 🚀 Transfer Learning
- 🔥 Fine-tuning pretrained models
- 📊 Accuracy & Loss visualization
- 💾 Best model saving
- 🌐 Flask web application
- 📤 Image upload interface
- 🎯 Prediction with confidence score

---

# 📁 Project Structure

```text
deep-learning-image-classification
│
├── app/
├── config/
├── models/
├── training/
├── utils/
├── templates/
├── static/
├── assets/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🛠️ Technologies Used

| Technology | Purpose |
|------------|----------|
| Python | Programming Language |
| TensorFlow | Deep Learning |
| Keras | Neural Networks |
| Flask | Web Application |
| NumPy | Numerical Computing |
| Matplotlib | Visualization |
| OpenCV | Image Processing |

---

# 🧠 Models Used

## 1️⃣ Custom CNN

- Convolution Layers
- Max Pooling
- Batch Normalization
- Dropout
- Dense Layers

---

## 2️⃣ Transfer Learning

The project also uses Transfer Learning with:

- Feature Extraction
- Warm-up Training
- Fine Tuning

---

# 📊 Training Pipeline

```text
Dataset
   │
   ▼
Image Preprocessing
   │
   ▼
Data Augmentation
   │
   ▼
Model Training
   │
   ▼
Validation
   │
   ▼
Testing
   │
   ▼
Prediction
```

---
📈 Results

This project evaluates and compares the performance of a Custom CNN and a Transfer Learning model.

🎯 Training Accuracy
🧠 Custom CNN
```
```
![Accuracy](results/cnn/accuracy.png)
```



🚀 Transfer Learning
```
```
```
![Accuracy](results/transfer/accuracy.png)
---



📉 Training Loss
🧠 Custom CNN
![Loss](results/cnn/loss.png)

🚀 Transfer Learning
![Loss](results/transfer/loss.png)

📊 Confusion Matrix
🧠 Custom CNN

![Confusion Matrix](results/cnn/confusion_matrix.png)

🚀 Transfer Learning

![Confusion Matrix](results/transfer/confusion_matrix.png)


# 🌐 Flask Web Application

The web application allows users to:

- Upload an image
- Predict its class
- Display prediction confidence
- View results instantly

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/daniyaljumshaid/deep-learning-image-classification.git
```

Move into project

```bash
cd deep-learning-image-classification
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Flask

```bash
python app.py
```

---

# 📂 Dataset

Place your dataset inside:

```text
dataset/
```

Example:

```text
dataset
│
├── class_1
├── class_2
├── class_3
└── ...
```

---

# 🚀 Future Improvements

- Mobile Application
- Docker Support
- REST API
- Model Comparison Dashboard
- Cloud Deployment
- More Transfer Learning Models
- Explainable AI (Grad-CAM)
- Hyperparameter Optimization

---

# 📚 Learning Outcomes

This project helped in understanding:

- Image preprocessing
- CNN architecture
- Transfer Learning
- Fine-Tuning
- TensorFlow & Keras
- Model evaluation
- Flask deployment
- Deep Learning workflow

---

# 👨‍💻 Author

### Daniyal Jumshaid

**BS Computer Science**

University of Engineering and Technology (UET), Lahore

GitHub:
https://github.com/daniyaljumshaid

---

# ⭐ Support

If you found this project helpful,

⭐ Star this repository

🍴 Fork it

📢 Share it

---

<div align="center">

### Thank you for visiting ❤️

</div>