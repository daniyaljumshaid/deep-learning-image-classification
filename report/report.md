<style>
@media print {
  .page-border {
    position: fixed;
    top: 0.5in;
    left: 0.5in;
    right: 0.5in;
    bottom: 0.5in;
    border: 2px solid #000;
    pointer-events: none;
  }
  .page-number:after {
    content: counter(page);
    position: fixed;
    bottom: 0.35in;
    right: 0.6in;
    font-size: 11pt;
  }
}
</style>

<div class="page-border"></div>
<div class="page-number"></div>

<div align="center">

# Machine Learning

**Handwritten Urdu Alphabets Recognition System**

<!-- Add a logo image here if desired, for example: <img src="../assets/uet_logo.png" width="140" /> -->

**Submitted By**

Daniyal Jumshaid &nbsp;&nbsp;&nbsp;&nbsp; 2023-CS-734

**Section-C**

**Submitted to**

Mam Namra Sheikh

**Department of Computer Science**

**University of Engineering and Technology, Lahore**

</div>

<div style="page-break-after: always;"></div>

# Handwritten Urdu Alphabets Recognition System

## Introduction
Handwritten Urdu alphabet recognition is a practical computer vision task with real-world use in education, digitization, and accessibility. Mobile-captured handwriting adds variability in lighting, noise, focus, and writing style. This report presents an end-to-end machine learning solution from data collection to evaluation and deployment-ready inference, aligning with CLO-3 by integrating preprocessing, model selection, and tuning.

## Problem Statement
Design and implement a system that recognizes handwritten Urdu alphabets captured in real-world conditions using mobile phone cameras. The system should be robust to noise, lighting changes, and diverse handwriting styles, and must output accurate class predictions for any new input image.

## Objectives
- Collect a labeled dataset of handwritten Urdu alphabets captured by the student.
- Build a preprocessing pipeline to normalize image quality and reduce noise.
- Train a custom CNN baseline and a transfer learning model for comparison.
- Evaluate performance using standard metrics and confusion matrices.
- Save trained models for reuse and inference.

## Dataset Collection (Student Captured Images)
Images are captured by the student using a mobile phone camera. Each Urdu alphabet is written in the student’s own handwriting under varying lighting and backgrounds to simulate real-world variability. Images are organized into per-class folders under dataset/raw/ so labels are inferred from folder names.

Dataset size in this project is 32 Urdu alphabet classes with 5 images per class (approximately 160 images total). A larger dataset yields better generalization, especially for visually similar characters.

## Methodology (End-to-End Pipeline)
1. Data acquisition: capture and organize images by class.
2. Preprocessing: resize, denoise, normalize, and optionally threshold.
3. Dataset split: per-class train/validation/test partitions (balanced splits with small counts).
4. Model training: custom CNN baseline and transfer learning.
5. Evaluation: compute metrics and generate visualizations.
6. Deployment: save trained models and provide inference scripts.

This pipeline demonstrates depth of analysis (A2), depth of knowledge (A3), and interdependence (A8).

## Tools and Environment
Python implementation with TensorFlow/Keras (modeling), OpenCV (preprocessing), scikit-learn (splitting/metrics), and Matplotlib/Seaborn (plots). Trained weights are saved in Keras format (e.g., cnn_best.keras, transfer_best.keras).

## Data Preprocessing
Steps and rationale:
- Resize to 128x128 to standardize input size and reduce computation.
- Grayscale conversion to remove unnecessary color information.
- Denoising (NLM filter) to reduce camera noise while preserving strokes.
- Normalization to [0, 1] for stable optimization.
- Optional thresholding to emphasize stroke structure in low contrast cases.

## Model Architecture
### CNN (Primary Model)
The primary model is a custom Convolutional Neural Network with multiple convolution and pooling blocks, followed by fully connected layers and dropout. The design captures low-level edges in early layers and higher-level stroke patterns in later layers. Dropout regularization is used to mitigate overfitting.

### Alternative Models (Brief Mention)
Transfer learning with MobileNetV2 is included as an alternative approach that leverages pretrained features. It is beneficial for smaller datasets and often improves generalization with limited data. This report focuses on CNN as the preferred model for clarity and interpretability, while transfer learning results are used for comparison.

## Training Process
Training uses per-class splits for balance. Key practices include early stopping, checkpointing of best weights, and learning rate scheduling. Training accuracy and loss curves are generated to visualize convergence and detect overfitting.

## Evaluation Metrics
Model performance is evaluated using multiple metrics:
- Accuracy: overall correctness of predictions.
- Precision: reliability of predicted classes.
- Recall: coverage of actual classes.
- F1-score: harmonic mean of precision and recall.

A confusion matrix is generated to identify which alphabets are commonly confused and to support deeper error analysis.

## Comparative Analysis
CNN trains faster and is simpler, while transfer learning usually performs better on small datasets due to pretrained features. Comparison includes accuracy/F1, training time, overfitting gap, and confusion matrices, aligning with CCP rubric requirements.

## Results
Exact evaluation values from the current run are reported below.

CNN (custom): accuracy = 0.1220, precision_macro = 0.0113, recall_macro = 0.0526, f1_macro = 0.0175. Final training loss = 1.4473 and final validation loss = 13.0059. The best model performance was obtained from the checkpoint with the highest validation accuracy and saved as cnn_best.keras.

Transfer learning (MobileNetV2): accuracy = 0.9085, precision_macro = 0.6583, recall_macro = 0.7000, f1_macro = 0.6696. Final training loss = 0.0536 and final validation loss = 0.4018. The best model performance was obtained from the checkpoint with the highest validation accuracy and saved as transfer_best.keras.

The transfer learning model outperformed the CNN because the dataset has only five images per class, and pretrained features provide stronger generalization under low-data conditions.

The confusion matrix revealed that certain visually similar alphabets (e.g., shapes with similar strokes) were more frequently misclassified, indicating feature overlap in handwritten patterns.

<style>
  .figure-block {
    page-break-inside: avoid;
    break-inside: avoid;
    margin: 8px 0 12px 0;
  }
  .figure-block h3 {
    margin-bottom: 6px;
  }
  .figure-block img {
    display: block;
    max-width: 100%;
    max-height: 3.2in;
    object-fit: contain;
  }
</style>

<div class="figure-block">

### Training Curves (CNN)

![CNN accuracy curve](results/cnn/accuracy.png)

![CNN loss curve](results/cnn/loss.png)

</div>

<div class="figure-block">

### Confusion Matrix (CNN)

![CNN confusion matrix](results/cnn/confusion_matrix.png)

</div>

<div class="figure-block">

### Training Curves (Transfer Learning)

![Transfer accuracy curve](results/transfer/accuracy.png)

![Transfer loss curve](results/transfer/loss.png)

</div>

<div class="figure-block">

### Confusion Matrix (Transfer Learning)

![Transfer confusion matrix](results/transfer/confusion_matrix.png)

</div>

<div class="figure-block">

### Model Comparison

![Model comparison](results/comparison.png)

</div>

## Conclusion
This project demonstrates a complete end-to-end ML pipeline for handwritten Urdu alphabet recognition. Structured preprocessing, model training, and evaluation provide a clear, reproducible workflow, and saved weights enable inference on new mobile images.

## Future Improvements
- Expand the dataset with more writers and capture conditions.
- Add elastic deformation augmentation to simulate handwriting variability.
- Experiment with larger backbones or ensembles.
- Incorporate background removal for robustness.
- Build a lightweight mobile app for real-time capture and prediction.
