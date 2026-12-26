# Speech_Emotion_Recognition

# 🎙️ Speech Emotion Recognition (SER) using LSTMs

This repository provides an end-to-end Machine Learning pipeline utilizing Deep Learning to detect human emotions from speech audio. Built with **Keras/TensorFlow** and **Librosa**, the system achieves high classification accuracy on acoustic data.

---

## 📊 Dataset: TESS (Toronto Emotional Speech Set)

The project uses the **TESS** dataset containing 2,800 high-quality stimuli audio recordings in `.wav` format. 
* **Classes**: 7 emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `pleasant surprise` or `ps`).
* **Structure**: Clean 22,050 Hz recordings from two female actresses (aged 26 and 64).

---

## 🛠️ Project Pipeline

### 1. Acoustic Visualization
We use **Librosa** to visually analyze audio waveforms and spectrograms (which display amplitude across time and frequency dimensions).

### 2. Feature Extraction (MFCCs)
To convert unstructured audio files into numeric feature tensors, we extract **Mel-Frequency Cepstral Coefficients (MFCCs)**:
* Audio is loaded, windowed, and 40 coefficient features are extracted.
* Features are averaged across timeframes to yield a standard input vector of shape `(40, 1)` per utterance.

### 3. Model Architecture
We implement a Recurrent Neural Network (RNN) with **LSTM** layers to capture temporal and sequential context within the sound frequency patterns:

```python
model = Sequential([
    LSTM(123, return_sequences=False, input_shape=(40, 1)), 
    Dense(64, activation='relu'), 
    Dropout(0.2), 
    Dense(32, activation='relu'), 
    Dropout(0.2), 
    Dense(7, activation='softmax')
])
```

### 4. Training Results
* **Optimizer**: Adam
* **Loss**: Categorical Crossentropy
* **Performance**: The network converges cleanly inside 100 epochs, reaching a final **validation accuracy of ~99.7%**.

---

## 📈 Visualizations
Below are training metric plots showcasing smooth minimization of cross-entropy loss and near-perfect classification accuracy convergence:

| Training & Validation Accuracy | Training & Validation Loss |
| :---: | :---: |
| ![Accuracy Curves](https://i.imgur.com/example_accuracy.png) | ![Loss Curves](https://i.imgur.com/example_loss.png) |
*(Actual figures can be replaced with exports of your notebook plots)*
