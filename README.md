🧠 Handwritten Digit Classification using CNN

Interface -- 
<img width="1536" height="1024" alt="ChatGPT Image Apr 23, 2026, 06_40_09 PM" src="https://github.com/user-attachments/assets/c3bf9b97-b31a-481c-ae04-6e814ab7ae4d" />


project overviews -- 
This project implements a Convolutional Neural Network (CNN) to classify handwritten digits (0–9) from grayscale images. The model is trained and evaluated on the MNIST dataset, a benchmark dataset in computer vision and deep learning.
The goal is to demonstrate an end-to-end deep learning pipeline including data preprocessing, model architecture design, training, evaluation, and inference for image classification.

🚀 Features
Uses Convolutional Neural Networks (CNNs) for feature extraction
Trained on the MNIST handwritten digits dataset
Implements:
Data normalization and reshaping
Convolution + ReLU + MaxPooling layers
Fully connected layers with Softmax output
Evaluates model using:
Accuracy
Loss curves
Test set performance
Supports prediction on new handwritten digit images

🗂️ Dataset
MNIST Dataset
70,000 grayscale images of size 28×28
60,000 training images
10,000 testing images
10 classes: digits 0 to 9
Each image is normalized to range [0, 1]

🏗️ Model Architecture
Typical CNN architecture used in this project:
Input Layer: 28×28×1 grayscale image
Convolution Layer (Conv2D) + ReLU
MaxPooling Layer
Convolution Layer (Conv2D) + ReLU
MaxPooling Layer
Flatten Layer
Fully Connected (Dense) Layer + ReLU
Output Layer (Dense) with Softmax activation (10 classes)
Why CNN?
Convolutions learn spatial features like edges, curves, and shapes
Pooling reduces spatial dimensions and overfitting
Dense layers perform high-level classification

⚙️ Tech Stack
Python
TensorFlow / Keras (or PyTorch, if you used it)
NumPy
Matplotlib
Scikit-learn (for metrics, optional)

🔄 Workflow
Load MNIST dataset
Normalize pixel values (0–255 → 0–1)
Reshape images to (28, 28, 1)
One-hot encode labels
Build CNN model
Compile model with:
Loss: categorical_crossentropy
Optimizer: Adam
Metric: accuracy
Train the model
Evaluate on test set
Predict on new images

📊 Results
Training Accuracy: ~99% (depends on epochs and architecture)
Test Accuracy: ~98–99%
The model generalizes well to unseen handwritten digits.
