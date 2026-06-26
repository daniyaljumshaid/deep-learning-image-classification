# HANDWRITTEN URDU ALPHABETS RECOGNITION - PROJECT SETUP & EXECUTION

## Quick Start (Choose One Method)

### Method 1: Using Jupyter Notebook (Recommended)
1. Open VS Code terminal
2. Run: `jupyter notebook`
3. Navigate to `evaluation/evaluation_metrics.ipynb`
4. Run all cells

### Method 2: Python Script with Dependencies
```bash
# Install dependencies
pip install -r requirements.txt

# Run complete project pipeline
python run_full_project.py
```

### Method 3: Individual Steps (Manual Control)
```bash
# 1. Generate synthetic data
python generate_synthetic_data.py

# 2. Preprocess images
python preprocessing/prepare_dataset.py

# 3. Split dataset
python preprocessing/split_dataset.py

# 4. Train CNN
python training/train_cnn.py --epochs 30 --batch_size 32 --learning_rate 0.001

# 5. Train Transfer Learning
python training/train_transfer.py --epochs 20 --warmup_epochs 5 --batch_size 32

# 6. Evaluate CNN
python evaluation/evaluate.py --model_path models/cnn_best.keras --model_name cnn

# 7. Evaluate Transfer
python evaluation/evaluate.py --model_path models/transfer_best.keras --model_name transfer

# 8. Compare models
python evaluation/compare_models.py

# 9. Predict on new images
python predict.py --model_path models/cnn_best.keras --image_path <path_to_image>
```

## Project Structure

```
ml/
├── dataset/
│   ├── raw/                    # Your mobile-captured images organized by class
│   ├── processed/              # Preprocessed images (generated)
│   ├── labels.txt              # Class names
│   └── splits.json             # Train/val/test split (generated)
├── preprocessing/
│   ├── image_ops.py           # Core image preprocessing functions
│   ├── prepare_dataset.py      # Resize, denoise, threshold images
│   └── split_dataset.py        # Stratified train/val/test split
├── models/
│   ├── cnn_model.py            # Custom CNN architecture
│   ├── transfer_model.py        # Transfer learning (MobileNetV2/ResNet50)
│   ├── cnn_best.keras          # Saved best CNN weights
│   └── transfer_best.keras      # Saved best transfer weights
├── training/
│   ├── data_pipeline.py        # TF data loading with augmentation
│   ├── train_cnn.py            # CNN training script
│   ├── train_transfer.py        # Transfer learning training script
│   └── tune_cnn.py             # Hyperparameter tuning
├── evaluation/
│   ├── evaluate.py             # Per-model evaluation (metrics, confusion matrix)
│   ├── compare_models.py        # Model comparison charts
│   ├── evaluation_metrics.ipynb # Complete evaluation notebook
├── results/
│   ├── cnn/                     # CNN results (metrics, plots)
│   ├── transfer/                # Transfer results
│   └── comparison.csv/png        # Model comparison
├── report/
│   └── report.md               # Full project report
├── config.py                    # Project settings
├── generate_synthetic_data.py   # Create sample data for testing
├── run_full_project.py          # End-to-end automation
├── predict.py                   # Inference on new images
└── requirements.txt             # Python dependencies
```

## Configuration (edit config.py)

```python
IMG_SIZE = (128, 128)           # Image resize dimension
USE_GRAYSCALE = True             # Convert to grayscale
APPLY_DENOISE = True             # Remove noise
APPLY_THRESHOLD = False          # Apply binary threshold
TRAIN_SPLIT = 0.7               # 70% training
VAL_SPLIT = 0.15                # 15% validation
TEST_SPLIT = 0.15               # 15% test
```

## Understanding the Project

### Data Preprocessing
- **Resize**: Normalize all images to 128x128
- **Denoise**: Remove mobile camera noise with NLM denoising
- **Grayscale**: Convert to 1-channel (color not informative)
- **Normalize**: Scale pixel values to [0, 1]
- **Optional Threshold**: Emphasize strokes (disabled by default)

### Data Augmentation (improves generalization)
- **Rotation**: ±8 degrees (different writing angles)
- **Zoom**: ±10% (camera distance variation)
- **Translation**: ±10% shift (off-center writing)
- **Brightness**: ±15% (lighting variation)

### Models

**CNN (Custom Architecture)**
- 3 convolutional blocks (32, 64, 128 filters)
- Batch normalization for stability
- MaxPooling to reduce dimensions
- Dropout (0.3) to prevent overfitting
- 256-unit dense layer + softmax output
- Training: ~2-5 minutes on CPU

**Transfer Learning (MobileNetV2)**
- Pretrained on ImageNet (1.4M images)
- Frozen backbone + trainable head
- Warmup phase (frozen base) + fine-tuning phase (unfrozen)
- Better generalization with limited data
- Training: ~3-8 minutes on CPU

### Evaluation Metrics

- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP) - "of positives predicted, how many correct"
- **Recall**: TP / (TP + FN) - "of actual positives, how many found"
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall) - balanced metric
- **Confusion Matrix**: Class-by-class predictions
- **Classification Report**: Per-class detailed metrics

## Expected Results (Synthetic Data)

With synthetic data:
- CNN Accuracy: ~85-92%
- Transfer Accuracy: ~88-95%
- Training time: ~5-10 minutes total on CPU
- Transfer Learning typically outperforms CNN with limited data

With real mobile-captured data:
- Accuracy: 75-90% depending on data quality
- Real-world images introduce lighting/angle challenges

## Rubric Coverage (Level 5)

✓ Multiple models (CNN + Transfer Learning)
✓ Detailed comparison (metrics table + graphs)
✓ Multiple evaluation metrics (accuracy, precision, recall, F1, macro/weighted)
✓ Graphs (confusion matrix, comparison charts, training curves)
✓ Confusion matrix (per-model visualization)
✓ Real-world testing (mobile image inference)
✓ Augmentation (rotation, zoom, brightness, shift)
✓ Explanation of decisions (preprocessing, augmentation, metric choices)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "ModuleNotFoundError: No module named 'tensorflow'" | Run `pip install -r requirements.txt` |
| "FileNotFoundError: dataset/raw" | Run `python generate_synthetic_data.py` first |
| "No model found" | Ensure training scripts completed successfully |
| Out of memory | Reduce batch_size in config.py or training scripts |
| Slow performance | CPU training is normal; consider GPU setup with CUDA |

## For University Viva

1. **Show the project structure** - demonstrates organization
2. **Run the notebook cells** - shows real-time execution
3. **Explain preprocessing** - resizing, denoising, augmentation
4. **Show confusion matrix** - identifies alphabet confusions
5. **Compare models** - CNN vs Transfer, explain trade-offs
6. **Discuss real-world challenges** - lighting, noise, angles
7. **Future improvements** - more data, ensemble models, fine-tuning parameters
