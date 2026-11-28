# bifurcation-lstm
A deep learning project implementing a Stacked LSTM neural network to model and forecast chaotic time-series data generated via the logistic map bifurcation process.
# Bifurcation & Chaos Prediction with LSTM 📈🤖

This repository explores the prediction of complex dynamical systems using deep learning. Specifically, it generates a time series from the **Logistic Map**—a classic non-linear demographic model that transitions from a stable state to **bifurcation and chaos**—and trains a stacked **LSTM (Long Short-Term Memory)** neural network to forecast future states.

## 🧠 Project Background & Motivation
Non-linear systems and bifurcation phenomena appear across numerous scientific domains, from cellular bifurcation in oncology to population dynamics in biology. This project bridges **computational biology/dynamical systems** with **deep learning**, testing whether recurrent neural networks can successfully capture and forecast chaotic behavior as system parameters ($\mu$ or $r$) vary.

## 🚀 Key Features
* **Synthetic Data Generation:** Simulates the logistic map equation $x_{n+1} = r \cdot x_n \cdot (1 - x_n)$ with a dynamically increasing parameter $r$ from $3.5$ to $4.0$.
* **Data Preprocessing Pipeline:** Features MinMax scaling (`[0, 1]`) and sliding-window time series preparation (`look_back = 60`).
* **Stacked LSTM Architecture:** Built using TensorFlow/Keras with multiple LSTM layers, Dropout regularization to prevent overfitting, and an Adam optimizer.
* **Training Optimization:** Implements `EarlyStopping` based on validation loss to ensure optimal model weights.
* **Comprehensive Visualization:** Evaluates performance by plotting training history, actual vs. predicted training data, and actual vs. forecasted chaotic states with RMSE metrics.

## 🛠️ Tech Stack & Libraries
* **Python**
* **TensorFlow / Keras**
* **NumPy & Pandas**
* **Scikit-learn** (MinMax Scaler, MSE evaluation)
* **Matplotlib**

## 📊 Results & Visualization
The model processes the transition from predictable periodicity to chaos. The testing phase evaluates the model's ability to extrapolate through the chaotic regime, quantified via Root Mean Squared Error (RMSE).

---
*Developed as part of computational modeling and machine learning research initiatives.*
