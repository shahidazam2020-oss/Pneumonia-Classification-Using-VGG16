<div align="center">

# 🫁 Pneumonia Classification Using VGG16

### Deep Learning • Transfer Learning • Medical Image Classification

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-Neural%20Networks-red?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/VGG16-Transfer%20Learning-purple?style=for-the-badge" alt="VGG16">
</p>

<p>
  <img src="https://img.shields.io/github/stars/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16?style=flat-square&logo=github&color=yellow" alt="Stars">
  <img src="https://img.shields.io/github/forks/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16?style=flat-square&logo=github" alt="Forks">
  <img src="https://img.shields.io/github/last-commit/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16?style=flat-square&logo=git" alt="Last Commit">
  <img src="https://img.shields.io/github/repo-size/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16?style=flat-square&logo=github" alt="Repository Size">
</p>

<p>
  <b>Classifying Chest X-Ray Images into Normal and Pneumonia Categories Using VGG16 Transfer Learning</b>
</p>

<a href="https://github.com/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16">
  <img src="https://img.shields.io/badge/Explore%20Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="Explore Repository">
</a>
<a href="https://github.com/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16/blob/master/Pneumonia%20Classiifcation.ipynb">
  <img src="https://img.shields.io/badge/View%20Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="View Notebook">
</a>

</div>

---

## 📌 Table of Contents

- [📖 Project Overview](#-project-overview)
- [🎯 Project Objectives](#-project-objectives)
- [✨ Key Features](#-key-features)
- [📂 Dataset Description](#-dataset-description)
- [🔍 Exploratory Data Visualization](#-exploratory-data-visualization)
- [⚙️ Data Preprocessing](#️-data-preprocessing)
- [🔄 Data Augmentation](#-data-augmentation)
- [🧠 VGG16 Model Architecture](#-vgg16-model-architecture)
- [📊 Model Configuration](#-model-configuration)
- [🔬 Training Methodology](#-training-methodology)
- [📈 Training and Validation Analysis](#-training-and-validation-analysis)
- [🧪 Model Evaluation](#-model-evaluation)
- [🔥 Confusion Matrix](#-confusion-matrix)
- [📋 Classification Report](#-classification-report)
- [🔮 Model Predictions](#-model-predictions)
- [🛠️ Technology Stack](#️-technology-stack)
- [🔄 Complete Project Workflow](#-complete-project-workflow)
- [🏗️ Project Architecture](#️-project-architecture)
- [🚀 Installation and Setup](#-installation-and-setup)
- [▶️ How to Run](#️-how-to-run)
- [📁 Repository Structure](#-repository-structure)
- [📊 Results Dashboard](#-results-dashboard)
- [💡 Learning Outcomes](#-learning-outcomes)
- [⚠️ Limitations and Considerations](#️-limitations-and-considerations)
- [🛣️ Future Improvements](#️-future-improvements)
- [🤝 Contributing](#-contributing)
- [📚 References](#-references)
- [👨‍💻 About the Developer](#-about-the-developer)
- [📬 Connect With Me](#-connect-with-me)
- [⭐ Support This Project](#-support-this-project)

---

## 📖 Project Overview

**Pneumonia Classification Using VGG16** is a deep learning project that applies transfer learning to classify chest X-ray images into two categories:

- 🟢 **Normal:** Chest X-ray images belonging to the Normal class.
- 🔴 **Pneumonia:** Chest X-ray images belonging to the Pneumonia class.

The project uses the **VGG16 convolutional neural network (CNN)** with pretrained ImageNet weights as a feature extraction backbone. Additional fully connected layers are added to perform binary classification.

The implementation uses Python, TensorFlow, and Keras to build, train, validate, and evaluate the model.

The project demonstrates how pretrained convolutional neural networks can be adapted to medical image classification tasks.

### 🎯 Main Goal

To develop an educational deep learning pipeline that learns visual patterns from chest X-ray images and predicts whether an image belongs to the Normal or Pneumonia category.

---

## 🎯 Project Objectives

The primary objectives of this project are:

1. Understand the application of deep learning in medical image classification.
2. Explore and visualize chest X-ray image datasets.
3. Perform image preprocessing and normalization.
4. Apply data augmentation to training images.
5. Implement transfer learning using pretrained VGG16.
6. Build custom classification layers.
7. Train and validate a binary image classification model.
8. Evaluate model performance using test data.
9. Analyze training and validation accuracy and loss.
10. Generate confusion matrices and classification reports.
11. Understand the practical workflow of CNN-based image classification.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🫁 Binary Classification | Classifies images as Normal or Pneumonia |
| 🧠 VGG16 Architecture | Uses pretrained VGG16 as a feature extractor |
| 🔄 Transfer Learning | Reuses ImageNet pretrained weights |
| 🖼️ Image Preprocessing | Resizes images to 224 × 224 |
| 📐 Normalization | Scales pixel values between 0 and 1 |
| 🔀 Data Augmentation | Applies rotation, zoom, and horizontal flipping |
| 📊 Dataset Visualization | Displays sample chest X-ray images |
| 🏋️ Model Training | Trains the custom classification layers |
| 📈 Learning Curves | Analyzes training and validation performance |
| 🧪 Model Evaluation | Evaluates the model on test data |
| 🔥 Confusion Matrix | Examines correct and incorrect predictions |
| 📋 Classification Report | Reports precision, recall, F1-score, and support |
| 🔮 Predictions | Generates Normal/Pneumonia predictions |

---

## 📂 Dataset Description

The project uses the **Chest X-Ray Pneumonia Dataset**, containing chest X-ray images organized into two classes.

### Dataset Categories

| Class | Description | Label |
|---|---|---|
| Normal | Chest X-ray images categorized as normal | 0 |
| Pneumonia | Chest X-ray images categorized as pneumonia | 1 |

### Dataset Organization

The dataset is divided into three subsets:

```text
Chest-X-Ray-Dataset/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### Image Input Configuration

| Parameter | Configuration |
|---|---|
| Image Type | Chest X-Ray |
| Image Size | 224 × 224 |
| Color Channels | 3 |
| Input Shape | (224, 224, 3) |
| Classification Type | Binary |
| Classes | Normal, Pneumonia |

**Dataset Note:** The dataset is not listed among the repository's current files. Download and configure it separately before running the notebook.

---

## 🔍 Exploratory Data Visualization

Before model training, sample images are displayed to understand the dataset and verify that images are loaded correctly.

The visualization helps with:

- Understanding image characteristics.
- Identifying the two classification categories.
- Checking image dimensions and appearance.
- Observing visual differences between sample images.
- Confirming that the dataset is loaded correctly.

### Sample Image Categories

```text
       CHEST X-RAY CLASSIFICATION

     ┌─────────────────────────────┐
     │                             │
     │       NORMAL IMAGE          │
     │                             │
     └─────────────────────────────┘

     ┌─────────────────────────────┐
     │                             │
     │      PNEUMONIA IMAGE        │
     │                             │
     └─────────────────────────────┘
```

---

## ⚙️ Data Preprocessing

Image preprocessing prepares the chest X-ray images for the VGG16 architecture.

### 1. Image Resizing

All input images are resized to:

```python
target_size = (224, 224)
```

### 2. Image Normalization

Pixel values are normalized by dividing them by 255.

```python
rescale = 1.0 / 255
```

This transforms pixel values from:

```text
Original Range:    0 – 255
Normalized Range:  0 – 1
```

### 3. Dataset Preparation

The images are loaded into training, validation, and testing generators.

- Training data is used to train the model.
- Validation data is used to monitor performance during training.
- Testing data is used for final evaluation.

---

## 🔄 Data Augmentation

Data augmentation introduces variations into training images to help the model generalize to different image appearances.

The project applies the following augmentation techniques:

| Technique | Purpose |
|---|---|
| Rotation | Introduces variations in image orientation |
| Zoom | Simulates different image scales |
| Horizontal Flipping | Adds horizontally flipped image variations |
| Rescaling | Normalizes pixel values |

### Augmentation Workflow

```mermaid
flowchart TD
    A[Original Chest X-Ray] --> B[Image Resizing]
    B --> C[Rotation]
    C --> D[Zoom]
    D --> E[Horizontal Flip]
    E --> F[Normalized Training Image]
```

**Important:** Augmentation is applied to training images. Validation and testing images are rescaled without the training augmentation transformations.

---

## 🧠 VGG16 Model Architecture

The project uses **VGG16**, a deep convolutional neural network pretrained on ImageNet.

Instead of using the original VGG16 classification head, the project removes the top classification layers and adds custom layers for binary classification.

### Architecture Configuration

```python
base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False
```

The pretrained VGG16 layers are frozen during training.

### Custom Classification Architecture

```mermaid
flowchart TD
    A[Input Chest X-Ray<br/>224 × 224 × 3]
    B[VGG16 Pretrained Model]
    C[Feature Extraction]
    D[Flatten Layer]
    E[Dense Layer<br/>512 Neurons]
    F[ReLU Activation]
    G[Dropout<br/>0.5]
    H[Output Dense Layer<br/>1 Neuron]
    I[Sigmoid Activation]
    J[Binary Prediction]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
```

### Layer Description

| Layer | Function |
|---|---|
| Input Layer | Receives 224 × 224 × 3 images |
| VGG16 | Extracts pretrained visual features |
| Flatten | Converts feature maps into a vector |
| Dense (512) | Learns classification patterns |
| ReLU | Introduces non-linearity |
| Dropout (0.5) | Helps reduce overfitting |
| Dense (1) | Produces one output value |
| Sigmoid | Converts output into a probability |

### Classification Output

The final sigmoid layer produces a probability between 0 and 1.

```text
0 → Normal
1 → Pneumonia
```

A threshold of 0.5 is used to determine the predicted class.

---

## 📊 Model Configuration

The following configuration is used in the project:

| Parameter | Value |
|---|---|
| Model Architecture | VGG16 |
| Pretrained Weights | ImageNet |
| Include Top | False |
| Input Dimensions | 224 × 224 × 3 |
| Base Model Training | Frozen |
| Hidden Dense Neurons | 512 |
| Hidden Activation | ReLU |
| Dropout Rate | 0.5 |
| Output Neurons | 1 |
| Output Activation | Sigmoid |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | Binary Cross-Entropy |
| Epochs | 30 |
| Batch Size | 32 |

---

## 🔬 Training Methodology

The model follows a transfer learning approach.

### Training Process

1. Load the pretrained VGG16 architecture.
2. Initialize the model using ImageNet weights.
3. Remove the original classification head.
4. Freeze the pretrained base model.
5. Add custom dense classification layers.
6. Configure the Adam optimizer.
7. Use binary cross-entropy as the loss function.
8. Train the model using the training dataset.
9. Monitor model performance using validation data.
10. Evaluate the trained model using the test dataset.

### Training Configuration

```python
optimizer = Adam(learning_rate=0.0001)

loss = 'binary_crossentropy'

epochs = 30

batch_size = 32
```

---

## 📈 Training and Validation Analysis

Learning curves help visualize how the model performs throughout training.

The project generates training and validation accuracy and loss graphs.

### 1. Training and Validation Accuracy

Accuracy measures the proportion of correctly classified images.

The accuracy graph helps identify:

- Improvement in training performance.
- Changes in validation performance.
- Potential overfitting.
- Differences between training and validation accuracy.

### 2. Training and Validation Loss

Loss measures the error between the model's predictions and actual labels.

The loss graph helps understand:

- Model convergence.
- Training stability.
- Validation performance.
- Potential overfitting.

### Learning Curve Interpretation

```mermaid
flowchart TD
    A[Model Training] --> B[Training Accuracy]
    A --> C[Training Loss]
    A --> D[Validation Accuracy]
    A --> E[Validation Loss]

    B --> F[Learning Curve Analysis]
    C --> F
    D --> F
    E --> F

    F --> G[Performance Interpretation]
```

---

## 🧪 Model Evaluation

After training, the model is evaluated using the independent test dataset.

The project calculates:

- Test Loss
- Test Accuracy

### Evaluation Code

```python
test_loss, test_acc = model.evaluate(test_generator)

print(f"Test Accuracy: {test_acc:.2f}")
```

### Evaluation Objectives

- Measure classification performance on unseen test images.
- Examine model generalization.
- Understand the difference between training and testing performance.
- Identify possible classification errors.

**Note:** Actual test results should be added after executing the notebook. No accuracy value is assumed or fabricated in this README.

---

## 🔥 Confusion Matrix

A confusion matrix provides a detailed overview of classification performance.

It compares actual labels with predicted labels.

### Confusion Matrix Structure

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | True Negative (TN) | False Positive (FP) |
| Pneumonia | False Negative (FN) | True Positive (TP) |

### Understanding the Results

- **True Negative:** A Normal image correctly classified as Normal.
- **True Positive:** A Pneumonia image correctly classified as Pneumonia.
- **False Positive:** A Normal image incorrectly classified as Pneumonia.
- **False Negative:** A Pneumonia image incorrectly classified as Normal.

False negatives are particularly important to examine in medical image classification because they represent pneumonia cases predicted as Normal.

---

## 📋 Classification Report

The project generates a classification report using Scikit-learn.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision | Proportion of predicted positive cases that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Support | Number of actual samples in each class |

### Classification Report Code

```python
from sklearn.metrics import classification_report

report = classification_report(
    true_labels,
    predicted_labels,
    target_names=['Normal', 'Pneumonia']
)

print(report)
```

### Why These Metrics Matter

Accuracy alone may not provide sufficient information about a medical image classifier.

Precision, recall, and F1-score provide additional insight into the model's ability to distinguish between the two classes.

---

## 🔮 Model Predictions

The trained model generates probabilities for input chest X-ray images.

### Prediction Logic

```python
predicted_labels = (predictions > 0.5).astype(int)
```

### Output Interpretation

| Predicted Value | Classification |
|---|---|
| 0 | Normal |
| 1 | Pneumonia |

The model uses a threshold of 0.5 to convert predicted probabilities into binary labels.

**Example:**

```text
Model Probability: 0.82
Classification: Pneumonia

Model Probability: 0.21
Classification: Normal
```

These are illustrative examples, not measured outputs from the repository.

---

## 🛠️ Technology Stack

The project uses the following technologies and libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| VGG16 | Pretrained CNN architecture |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Classification metrics |
| Jupyter Notebook | Interactive development |
| Kaggle | Dataset access and experimentation |

### Technology Badges

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,opencv" alt="Python TensorFlow and OpenCV">
</p>

---

## 🔄 Complete Project Workflow

The complete project pipeline is illustrated below:

```mermaid
flowchart TD
    A[Chest X-Ray Dataset] --> B[Dataset Loading]
    B --> C[Image Visualization]
    C --> D[Image Preprocessing]
    D --> E[Image Resizing and Normalization]
    E --> F[Data Augmentation]
    F --> G[VGG16 Transfer Learning]
    G --> H[Custom Classification Layers]
    H --> I[Model Compilation]
    I --> J[Model Training]
    J --> K[Validation]
    K --> L[Model Evaluation]
    L --> M[Predictions]
    M --> N[Confusion Matrix]
    N --> O[Classification Report]
    O --> P[Performance Analysis]
```

---

## 🏗️ Project Architecture

The project follows a notebook-based deep learning workflow.

```mermaid
flowchart TB
    A[Chest X-Ray Dataset]
    B[Preprocessing Pipeline]
    C[Data Augmentation]
    D[VGG16 Feature Extractor]
    E[Custom Classification Head]
    F[Binary Classification]
    G[Evaluation and Visualization]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

### Main Components

1. **Dataset:** Provides Normal and Pneumonia chest X-ray images.
2. **Preprocessing:** Resizes and normalizes input images.
3. **Augmentation:** Introduces image variations during training.
4. **Feature Extraction:** Uses pretrained VGG16.
5. **Classification Head:** Learns the final binary classification.
6. **Evaluation:** Analyzes model performance using test data and classification metrics.

---

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/shahidazam2020-oss/Pneumonia-Classification-Using-VGG16.git
```

### 2. Navigate to the Project Directory

```bash
cd Pneumonia-Classification-Using-VGG16
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pandas jupyter
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook:

```text
Pneumonia Classiifcation.ipynb
```

**Environment note:** TensorFlow compatibility depends on your Python version and operating system. Use a supported Python/TensorFlow combination if installation fails.

---

## ▶️ How to Run

After installing the required libraries:

1. Download the Chest X-Ray Pneumonia dataset.
2. Extract the dataset.
3. Organize the images into training, validation, and testing folders.
4. Open the Jupyter Notebook.
5. Configure the dataset paths in the notebook if necessary.
6. Execute the notebook cells in sequence.
7. Load and preprocess the chest X-ray images.
8. Build the VGG16 transfer learning model.
9. Train the model for the configured epochs.
10. Evaluate the model using the test dataset.
11. Review the learning curves, confusion matrix, and classification report.

---

## 📁 Repository Structure

### Current Repository Structure

```text
Pneumonia-Classification-Using-VGG16/
│
├── Pneumonia Classiifcation.ipynb
│
└── README.md
```

### Recommended Future Structure

The following structure can be adopted as the project grows:

```text
Pneumonia-Classification-Using-VGG16/
│
├── README.md
│
├── Pneumonia Classiifcation.ipynb
│
├── requirements.txt
│
├── dataset/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   │
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   │
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
│
├── models/
│   └── pneumonia_vgg16_model.keras
│
└── results/
    ├── sample_images.png
    ├── training_accuracy.png
