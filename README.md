# 🖼️ Image Captioning Project (Generación de Descripciones de Imágenes)

## 📌 Overview
This project implements a deep learning model for automatic image caption generation. The system combines computer vision and natural language processing techniques to generate descriptive captions for input images.

The workflow includes:
- Model training using a CNN + RNN architecture
- Evaluation of model performance
- Inference on new images

---

## 🏗️ Project Structure

```
project2/
│
├── model.py                # Model architecture (CNN + RNN)
├── 2_Training.ipynb        # Training notebook
├── 3_Inference.ipynb       # Inference notebook
├── 2_Training.html         
├── 3_Inference.html
└── screenshots/
    ├── Training.png
    ├── Mode_well.png
    └── Mode_not_good.png
```
v
---

## ⚙️ Model Description

The model follows a common image captioning architecture:

- **CNN Encoder**: Extracts visual features from input images
- **RNN Decoder (LSTM)**: Generates captions word-by-word

This pipeline allows the model to learn the relationship between visual features and natural language.

---

## 🚀 Training Process

Training is performed using the notebook:

👉 `2_Training.ipynb`

The training process includes:
- Data preprocessing
- Feature extraction
- Sequence learning
- Loss optimization

### 📸 Training Example

![Training](screenshots/Training.png)

---

## 🔍 Inference

After training, the model is used to generate captions for new images.

👉 `3_Inference.ipynb`

### ✅ Good Predictions

![Good Model](screenshots/Mode_well.png)

### ❌ Poor Predictions

![Bad Model](screenshots/Mode_not_good.png)

---

## 📊 Results & Observations

- The model is capable of generating meaningful captions for clear and simple images.
- Performance decreases with:
  - Complex scenes
  - Occlusions
  - Unseen objects

---

## 🛠️ Technologies Used

- Python
- PyTorch
- Jupyter Notebook
- CNN (Encoder)
- LSTM (Decoder)

---

## ▶️ How to Run

1. Open `2_Training.ipynb` and run all cells to train the model
2. Open `3_Inference.ipynb` to test predictions

---

## 🎯 Key Takeaways

- End-to-end deep learning pipeline for image captioning
- Combination of vision + NLP
- Practical implementation of encoder-decoder architecture

---

## 👨‍💻 Author

Jose Luis Lazaro

---

## 📁 Notes

- Make sure screenshots folder is included when pushing to GitHub
- Notebooks can be viewed directly in GitHub or opened locally
