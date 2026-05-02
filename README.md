# Pneumonia Detection System

This project is a Deep Learning-based web application that uses a Convolutional Neural Network (CNN) to classify chest X-ray images as **Normal** or **Pneumonia**.

## 📂 Project Structure
As seen in the project explorer:
* **`data/chest_xray/`**: Contains the image dataset (train, test, and validation sets).
* **`train_model.py`**: Script for data preprocessing and training the CNN model.
* **`app.py`**: Flask web application for the user interface and model inference.
* **`pneumonia_model.h5`**: The saved trained model.
* **`templates/`**: HTML files for the web frontend (`index.html`, `upload.html`, etc.).
* **`requirements.txt`**: List of dependencies (TensorFlow, Flask, etc.).

## 🧠 Model Architecture
The CNN architecture defined in `train_model.py` includes:
* **Input Layer**: Accepts $150 \times 150 \times 3$ RGB images.
* **Convolutional Layers**: Three `Conv2D` layers (32, 64, and 128 filters) using ReLU activation.
* **Pooling**: `MaxPooling2D` layers to reduce dimensionality.
* **Classifier**: A `Flatten` layer followed by a `Dense` layer with 128 units and `Dropout(0.5)` to prevent overfitting.
* **Output**: A final `Dense` layer with `sigmoid` activation for binary classification.

## 🚀 How to Run

### 1. Setup
Activate your virtual environment:
```powershell
.\venv\Scripts\Activate.ps1
