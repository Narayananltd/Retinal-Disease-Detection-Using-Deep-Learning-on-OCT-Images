# Retinal Disease Detection Using Deep Learning on OCT Images

## Project Overview

This project focuses on developing a deep learning-based system for classifying retinal Optical Coherence Tomography (OCT) images into four categories: CNV, DME, DRUSEN, and NORMAL.

The project explores image preprocessing, neural network fundamentals using NumPy, CNN development using PyTorch, transfer learning with pretrained architectures, model evaluation, misclassification analysis, Grad-CAM explainability, and deployment through a Streamlit web application.

The objective is to develop, evaluate, and demonstrate a deep learning model capable of classifying retinal OCT images while exploring its performance, limitations, and interpretability.

## Objectives

- Understand and explore the retinal OCT image dataset.
- Perform image preprocessing, resizing, normalization, augmentation, and dataset splitting.
- Implement neural network fundamentals using NumPy.
- Build a custom CNN using PyTorch.
- Explore transfer learning with pretrained architectures.
- Compare multiple deep learning models.
- Evaluate the best-performing model using an independent test dataset.
- Analyze misclassified images.
- Implement Grad-CAM for model explainability.
- Develop an interactive Streamlit application for image classification.

## Dataset

**Dataset:** OCT2017 Retinal OCT Images

**Source:** Hugging Face – `zacharielegault/Kermany2017-OCT`

The dataset contains retinal OCT images categorized into four classes:

| Class | Description |
|---|---|
| CNV | Choroidal Neovascularization |
| DME | Diabetic Macular Edema |
| DRUSEN | Drusen |
| NORMAL | Normal retinal OCT images |

### Dataset Preparation

- Selected a balanced dataset of 1,000 images per class for training and validation preparation.
- Prepared an independent test dataset containing 250 images per class.
- Resized images to 224 × 224 pixels.
- Converted grayscale images into three-channel images for model compatibility.
- Applied normalization using ImageNet mean and standard deviation.
- Applied augmentation to training images using horizontal flipping and small-angle rotation.
- Used a stratified training and validation split.

### Dataset Split

| Dataset | Images | Distribution |
|---|---:|---|
| Training | 3,200 | 800 per class |
| Validation | 800 | 200 per class |
| Test | 1,000 | 250 per class |
| Total | 5,000 | Balanced across four classes |

The test dataset was prepared separately from the training and validation data.

## Technologies Used

- Python
- NumPy
- PyTorch
- Torchvision
- Matplotlib
- Seaborn
- Pillow (PIL)
- Streamlit
- Jupyter Notebook
- VS Code
- Git and GitHub

## Project Workflow

### 1. Dataset Understanding

- Dataset exploration.
- Class distribution analysis.
- Image dimensions and image mode analysis.
- Dataset selection and organization.

### 2. Image Preprocessing and Data Splitting

- Image resizing.
- Grayscale-to-RGB conversion.
- Normalization.
- Data augmentation.
- Stratified training and validation split.
- DataLoader preparation.

### 3. Test Dataset Preparation

- Independent test image extraction.
- Image resizing and organization.
- Test dataset verification.
- Data leakage checks.

### 4. Neural Network Fundamentals Using NumPy

Implemented and explored:

- Artificial neuron.
- Activation functions: ReLU, Sigmoid and Tanh.
- Forward propagation.
- Loss functions.
- Gradient descent.
- Backpropagation.
- Weight updates.
- Neural network learning using the AND gate example.

### 5. CNN Development Using PyTorch

- Convolutional layers.
- Activation functions.
- Pooling layers.
- Fully connected layers.
- Custom CNN architecture.
- Model training and validation.

### 6. Transfer Learning

Experimented with the following pretrained architectures:

- ResNet18
- MobileNetV2
- VGG16
- DenseNet121

Both feature extraction and fine-tuning approaches were explored where applicable.

### 7. Model Evaluation

Evaluated model performance using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Class-wise performance analysis.
- Misclassification analysis.

### 8. Grad-CAM Explainability

Implemented Grad-CAM manually using PyTorch to visualize image regions influencing model predictions.

- Target layer activation extraction.
- Gradient extraction.
- Gradient-weighted activation calculation.
- Heatmap generation.
- Heatmap overlay visualization.
- Correctly classified and misclassified sample analysis.

### 9. Streamlit Application

Developed an interactive web application that supports:

- OCT image upload.
- Retinal disease classification.
- Prediction confidence display.
- Class probability visualization.
- Grad-CAM explainability.
- Original image and heatmap comparison.
- Grad-CAM image download.
- Medical disclaimer.

## Model Experiments

Validation accuracy comparison:

| Model | Validation Accuracy |
|---|---:|
| Custom CNN – Experiment 1 | 71.25% |
| Custom CNN – Experiment 2 | 82.37% |
| ResNet18 – Feature Extraction | 78.88% |
| ResNet18 – Fine-Tuning | 94.13% |
| MobileNetV2 – Feature Extraction | 81.63% |
| VGG16 | 88.62% |
| DenseNet121 – Feature Extraction | 82.75% |

The fine-tuned ResNet18 achieved the highest validation accuracy among the evaluated models and was selected for final test evaluation and Streamlit deployment.

## Final Model Evaluation

**Selected model:** Fine-Tuned ResNet18

The selected model was evaluated using the independent test dataset containing 1,000 images.

| Metric | Result |
|---|---:|
| Test Accuracy | 92.40% |
| Correct Predictions | 924 |
| Incorrect Predictions | 76 |
| Test Images | 1,000 |
| Macro Precision | 92.50% |
| Macro Recall | 92.40% |
| Macro F1-Score | 92.40% |

### Class-wise Test Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| CNV | 89.31% | 93.60% | 91.41% |
| DME | 90.80% | 94.80% | 92.76% |
| DRUSEN | 91.95% | 86.80% | 89.30% |
| NORMAL | 97.93% | 94.40% | 96.13% |

### Misclassification Analysis

Misclassified test images were analyzed to understand the model's errors and class-specific challenges.

The analysis included:

- Total misclassification count.
- Error rate.
- Misclassification distribution across classes.
- Class-to-class prediction errors.
- Visual inspection of misclassified OCT images.
- Grad-CAM visualization of selected misclassified samples.

## Streamlit Application

The Streamlit application uses the fine-tuned ResNet18 model to classify uploaded OCT images.

### Application Features

- Upload OCT images.
- Display uploaded image information.
- Predict retinal image category.
- Display model confidence.
- Visualize class probabilities.
- Generate Grad-CAM heatmaps.
- Display original and Grad-CAM overlay images side by side.
- Download Grad-CAM overlay images.

### Run the Application

Activate the project virtual environment:

```bash
.\.venv\Scripts\Activate.ps1
```

Run Streamlit:

```bash
streamlit run dashboard/app.py
```

The application will open in the browser.

## Project Structure

```text
Retinal_Disease_Detection_Using_Deep_Learning_on_OCT_Images/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── selected_images/
│       ├── test_images/
│       └── splits/
│
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_preprocessing_and_data_splitting.ipynb
│   ├── 03_test_dataset_preparation.ipynb
│   ├── 04_neural_network_fundamentals_numpy.ipynb
│   └── 05_cnn_model_using_pytorch.ipynb
│
├── src/
│   ├── model.py
│   ├── predict.py
│   └── gradcam.py
│
├── models/
│   └── resnet18_finetune_best.pth
│
├── results/
│   ├── figures/
│   │   └── gradcam_examples/
│   └── reports/
│
├── dashboard/
│   └── app.py
│
├── presentation/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- The dataset used in this project is a selected and balanced subset rather than the entire original dataset.
- The model's performance may vary on OCT images from different devices, institutions, and patient populations.
- High model confidence does not guarantee correct classification.
- Grad-CAM visualizations provide model interpretability insights but do not establish clinical validity.
- The model has not been clinically validated.
- The application is intended for educational and research purposes only.

## Future Improvements

- Expand the dataset with more diverse OCT images.
- Explore further hyperparameter optimization.
- Evaluate model robustness and generalization.
- Improve confidence calibration.
- Explore additional explainability techniques.
- Investigate deployment and inference optimization.
- Conduct further validation on external datasets.

## Medical Disclaimer

This project is an educational and research prototype and is not intended to diagnose, treat, cure, or prevent any disease.

The model's predictions should not be used as a substitute for professional medical evaluation, diagnosis, or treatment. Retinal OCT images should be interpreted by qualified healthcare professionals.

## Author

Developed as a deep learning project exploring retinal OCT image classification, transfer learning, model evaluation, explainability, and deployment.
