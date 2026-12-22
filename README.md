# Yawn_Detection
# Real-Time Driver Yawning Detection System

A real-time driver yawning detection system developed using **Convolutional Neural Networks (CNN), TensorFlow, OpenCV, and MediaPipe** to identify yawning behaviour through webcam-based facial analysis.

## About the Project

Driver fatigue is an important factor affecting road safety. Yawning can be a potential behavioural indicator of tiredness and drowsiness.

This project uses Deep Learning and Computer Vision to detect yawning in real time through a webcam. A custom CNN model classifies mouth images into two categories: **Yawn** and **No Yawn**. MediaPipe Face Landmarker is used to detect facial landmarks and extract the mouth region from video frames.

The extracted mouth region is processed by the trained CNN model, and the predicted result is displayed in real time.

## Features

- Real-time yawning detection using webcam input.
- CNN-based classification of yawning and non-yawning images.
- Facial landmark detection using MediaPipe.
- Automatic mouth-region extraction from video frames.
- Frame-based prediction smoothing to reduce sudden changes.
- Live visual feedback using OpenCV.

## Technologies Used

- **Python 3.11** – Programming language
- **TensorFlow & Keras** – Deep Learning and CNN model development
- **OpenCV** – Webcam access and image processing
- **MediaPipe** – Facial landmark detection
- **NumPy** – Numerical operations
- **Google Colab** – Model training

## Dataset

The model was trained using the Yawn Dataset available on Kaggle.

**Dataset:** [Yawn Dataset – Kaggle](https://www.kaggle.com/datasets/davidvazquezcic/yawn-dataset)

The dataset contains two categories:

- **Yawn:** Images showing yawning.
- **No Yawn:** Images showing non-yawning mouth conditions.

### Data Preprocessing

- Images were resized to 128 × 128 pixels.
- Images were converted to RGB format.
- Pixel values were normalized to the range of 0 to 1.
- Data augmentation techniques were applied to improve model generalization.
- The dataset was divided into training, validation, and testing sets.

## Model Development

A custom Convolutional Neural Network (CNN) was developed to classify mouth images into yawning and non-yawning categories.

The CNN architecture consists of:

- Convolutional layers for feature extraction.
- Batch Normalization for training stability.
- Max Pooling layers for dimensionality reduction.
- Global Average Pooling.
- Fully Connected Dense layers.
- Dropout for reducing overfitting.
- Sigmoid activation for binary classification.

The trained model is saved in Keras format as `yawn_cnn_model.keras`.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nikhilesh-Kancherla/Yawn_Detection.git
```

Navigate to the project directory:

```bash
cd Yawn_Detection
```

### 2. Install Python 3.11

Install Python 3.11 and verify the installation:

```bash
python --version
```

### 3. Create a Virtual Environment

Create an isolated Python virtual environment:

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate
```

### 5. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 6. Install Dependencies

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

After installing the dependencies and activating the virtual environment, execute:

```bash
python detect.py
```

The application will:

1. Access the webcam.
2. Detect facial landmarks using MediaPipe.
3. Identify and extract the mouth region.
4. Resize and preprocess the extracted mouth image.
5. Pass the image to the trained CNN model.
6. Predict whether the mouth is in a yawning or non-yawning state.
7. Display the detection result in real time.

Press **Q** to close the webcam window.

## Model Files

The project uses the following pre-trained model files:

- `yawn_cnn_model.keras` – Trained CNN model for yawning classification.
- `face_landmarker.task` – MediaPipe Face Landmarker model.

Both files are required for real-time detection.

## Requirements

- Python 3.11
- Webcam
- Windows, Linux, or macOS
- Internet connection for initial dependency installation

---

*Note: This project is developed for educational and experimental purposes. Yawning detection alone cannot reliably determine whether a driver is drowsy.*
