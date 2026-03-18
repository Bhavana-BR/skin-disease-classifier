# 🔬 Skin Disease Classification using Deep Learning

A web-based medical AI application that classifies skin lesions as **Benign** or **Malignant** using Transfer Learning with MobileNetV2.

## 📌 Overview

This project uses a Convolutional Neural Network (MobileNetV2) pre-trained on ImageNet and fine-tuned on a dermoscopy skin lesion dataset to detect potentially malignant skin lesions from images.

## 🎯 Features

- Real-time skin lesion classification (Benign / Malignant)
- 82% validation accuracy using Transfer Learning
- Interactive Flask web interface for image upload and prediction
- Confidence score displayed with each prediction
- Data augmentation for improved model generalization

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow, Keras, MobileNetV2
- **Computer Vision:** OpenCV, Pillow
- **Web Framework:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Dataset:** Skin Cancer: Malignant vs Benign (Kaggle)

## 📁 Project Structure

```
skin-disease-classifier/
├── app.py                  # Flask web application
├── train.py                # Model training script
├── plot.py                 # Training visualization
├── templates/
│   └── index.html          # Web interface
├── static/                 # Static files
└── README.md
```

## 🚀 How to Run

**1. Clone the repository:**
```bash
git clone https://github.com/Bhavana-BR/skin-disease-classifier.git
cd skin-disease-classifier
```

**2. Install dependencies:**
```bash
pip install tensorflow opencv-python flask pillow matplotlib scikit-learn numpy pandas
```

**3. Download dataset:**
- Download "Skin Cancer: Malignant vs Benign" from [Kaggle](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign)
- Place train/ and test/ folders inside data/

**4. Train the model:**
```bash
python train.py
```

**5. Run the web app:**
```bash
python app.py
```

**6. Open browser:**
```
http://127.0.0.1:5000
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | 84.45% |
| Validation Accuracy | 82.16% |
| Architecture | MobileNetV2 (Transfer Learning) |
| Epochs | 12 (Early Stopping) |
| Dataset | Benign vs Malignant skin lesions |

## 🧠 How It Works

1. User uploads a dermoscopy skin lesion image
2. Image is preprocessed and resized to 224x224
3. MobileNetV2 extracts deep features from the image
4. Custom classification layers predict Benign or Malignant
5. Result displayed with confidence score

## ⚠️ Disclaimer

This application is for **educational purposes only** and is not a substitute for professional medical diagnosis. Always consult a qualified dermatologist for medical advice.

## 👩‍💻 Author

**Bhavana Boyapati**  
B.E. Computer Science & Engineering  
GM Institute of Technology, VTU Karnataka