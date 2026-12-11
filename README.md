# TensorFlow-Deep-Learning-Classification-Regression-Showcase
This repository contains a comprehensive Jupyter/Colab notebook demonstrating fundamental deep learning workflows using TensorFlow and Keras.

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Part 1: Image Classification (Fashion MNIST)](#part-1-image-classification-fashion-mnist)
3. [Part 2: Time-Series Temperature Regression](#part-2-time-series-temperature-regression)
4. [Installation & Requirements](#installation--requirements)
5. [Usage](#usage)
6. [Results & Key Takeaways](#results--key-takeaways)

---

## 🔍 Project Overview
This project serves as a step-by-step implementation of neural network models to solve different types of supervised learning challenges:
- **Classification**: Categorising 28x28 fashion images into 10 distinct clothing types.
- **Regression**: Predicting a future numeric value (temperature) based on a sliding look-back window of previous observations.

---

## 👕 Part 1: Image Classification (Fashion MNIST)
Using the standard **Fashion MNIST** dataset, this section walks through loading, visualising, building, compiling, and validating a neural network model.

### Workflow:
1. **Data Load & Split**: Loaded 60,000 training images and 10,000 test images.
2. **EDA**: Visualised individual garments with colourbars and verified dataset balance (exactly 6,000 images per class).
3. **Model Architecture**:
   - `Flatten` layer to reshape the 28x28 matrices into 784-element vectors.
   - `Dense` Hidden Layer (128 units, ReLU activation).
   - `Dense` Output Layer (10 logits for the 10 fashion classes).
4. **Compilation**: Compiled with `Adam` optimizer (learning rate = 0.001) and `SparseCategoricalCrossentropy` loss.
5. **Evaluation**: Plotted training/validation curves for loss and accuracy to monitor overfitting. 

---

## ☀️ Part 2: Time-Series Temperature Regression
This section models continuous physical phenomena by generating a synthetic temperature dataset utilising sine waves with random noise to simulate seasonality.

### Workflow:
1. **Data Preprocessing**: Restructured the 200-day series into an input matrix $X$ (containing the last 5 days) and target vector $y$ (the next-day temperature).
2. **Model Architecture**:
   - `Dense` Hidden Layer (64 units, ReLU activation).
   - Single-node output layer to predict the continuous temperature value.
3. **Evaluation**: Evaluated performance using Mean Squared Error (MSE), reaching a highly precise fit on the test partition.
4. **Interactive Prediction**: Includes a CLI loop that allows users to key in 5 sequential days of temperature to get tomorrow's forecast instantly.

---

## 💻 Installation & Requirements

To run this notebook locally, ensure you have the following packages installed:

```bash
pip install tensorflow numpy matplotlib scikit-learn
🚀 Usage
Open the notebook in Google Colab or your local Jupyter environment and execute all cells sequentially:

Run the setup blocks to initialise random seeds and import libraries.
Train the Fashion MNIST classifier and inspect the generated classification graphs.
Train the temperature regression model and enter your own test parameters in the User Interaction CLI block to see live predictions.
📊 Results & Key Takeaways
Fashion MNIST Classifier Accuracy: ~80.2% test accuracy.
Temperature Predictor MSE: 0.39 (indicating high precision in capturing simulated sine-wave seasonal cycles).
Visual Diagnostic: Learning curves show clear points where validation performance diverges from training performance, presenting great opportunities to experiment with Dropout or L2 regularisation.
