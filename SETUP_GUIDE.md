# COMPLETE SETUP GUIDE

## Step 1: Install Python (If Not Already Installed)

### Windows Option A: Microsoft Store
1. Open Windows 11 Settings
2. Go to Apps > App Execution Aliases
3. Toggle off Python (this removes the shortcut that redirects to Microsoft Store)
4. Download Python from https://www.python.org (version 3.8+)
5. During installation, **CHECK** "Add Python to PATH"

### Windows Option B: Direct Installation
Download and install from: https://www.python.org/downloads/

## Step 2: Verify Python Installation

Open Command Prompt and run:
```bash
python --version
pip --version
```

Should show Python 3.8+ and pip version

## Step 3: Install Dependencies

Navigate to the project folder and run:
```bash
cd C:\Users\J A Computers\Desktop\ml
pip install -r requirements.txt
```

This will install:
- TensorFlow 2.12+
- NumPy, SciPy
- OpenCV (cv2)
- scikit-learn
- Matplotlib, Seaborn
- Pandas

## Step 4: Run the Project

### Option A: Automated (Recommended)
Double-click `run_project.bat` - it will execute all steps automatically

### Option B: Python Script
```bash
python run_full_project.py
```

### Option C: Manual Steps
Run each command individually:
```bash
# 1. Generate data
python generate_synthetic_data.py

# 2. Preprocess
python preprocessing/prepare_dataset.py

# 3. Split
python preprocessing/split_dataset.py

# 4. Train CNN (15 epochs)
python training/train_cnn.py --epochs 15 --batch_size 16

# 5. Train Transfer (12 epochs)
python training/train_transfer.py --epochs 12 --warmup_epochs 5 --batch_size 16

# 6. Evaluate CNN
python evaluation/evaluate.py --model_path models/cnn_best.keras --model_name cnn

# 7. Evaluate Transfer
python evaluation/evaluate.py --model_path models/transfer_best.keras --model_name transfer

# 8. Compare
python evaluation/compare_models.py
```

## Step 5: View Results in Jupyter Notebook

### Install Jupyter (if needed):
```bash
pip install jupyter
```

### Open notebook:
```bash
jupyter notebook
```

Then navigate to and open: `evaluation/evaluation_metrics.ipynb`

Run all cells to see:
- Model evaluation metrics
- Confusion matrices
- Comparison graphs
- Real-world testing
- Augmentation preview

## Expected Output Structure

After running, you'll have:

```
ml/
├── dataset/
│   ├── raw/               # Original images
│   ├── processed/         # Preprocessed images
│   ├── labels.txt         # Alphabet class names
│   └── splits.json        # Train/val/test files
│
├── models/
│   ├── cnn_best.keras     # Best CNN weights
│   └── transfer_best.keras# Best Transfer weights
│
└── results/
    ├── cnn/
    │   ├── metrics.json
    │   ├── confusion_matrix.png
    │   └── classification_report.txt
    ├── transfer/
    │   ├── metrics.json
    │   ├── confusion_matrix.png
    │   └── classification_report.txt
    ├── comparison.csv
    └── comparison.png
```

## Troubleshooting

### "Python not found"
- Reinstall Python WITH "Add Python to PATH" checked
- Or use full path: `C:\Python39\python.exe` (adjust version number)

### "ModuleNotFoundError: tensorflow"
```bash
pip install --upgrade pip
pip install tensorflow
```

### "Permission denied" errors
Run Command Prompt as Administrator

### Out of Memory
Reduce batch size:
```bash
python training/train_cnn.py --batch_size 8
```

### "Port already in use" (Jupyter)
```bash
jupyter notebook --port 8889
```

## Performance Tips

- **GPU Acceleration**: Install CUDA + cuDNN + tensorflow-gpu
- **Faster Training**: Reduce epochs: `--epochs 5` instead of 15
- **Quick Test**: Use `--batch_size 8` instead of 32

## Project Rubric Compliance (Level 5)

✅ **Multiple Models**: CNN + Transfer Learning
✅ **Detailed Comparison**: Accuracy, precision, recall, F1, macro + weighted
✅ **Multiple Evaluation Metrics**: All sklearn metrics included
✅ **Graphs**: Training curves, confusion matrix, comparison charts
✅ **Confusion Matrix**: Per-model heatmaps
✅ **Real-World Testing**: Mobile image inference support
✅ **Augmentation**: Rotation, zoom, shift, brightness
✅ **Explanation of Decisions**: Comments in code, report.md

## For Your Viva (What to Show)

1. **Demo the notebook**: Show evaluation_metrics.ipynb with live results
2. **Explain preprocessing**: Show before/after images (preprocessing/)
3. **Compare models**: Point out confusion matrices and metrics
4. **Discuss choices**: Explain why each preprocessing step helps
5. **Show augmentation**: Display augmented samples in notebook
6. **Test on new image**: Use predict.py on a mobile photo

## File Descriptions

| File | Purpose |
|------|---------|
| `config.py` | Central configuration (image size, augmentation, splits) |
| `generate_synthetic_data.py` | Creates 200 sample images for testing |
| `run_full_project.py` | Orchestrates all pipeline steps |
| `run_project.bat` | Windows batch automation |
| `preprocessing/prepare_dataset.py` | Resize, denoise, normalize images |
| `preprocessing/split_dataset.py` | Create stratified train/val/test split |
| `training/data_pipeline.py` | TensorFlow data loading with augmentation |
| `training/train_cnn.py` | CNN model training |
| `training/train_transfer.py` | Transfer learning training (MobileNetV2) |
| `evaluation/evaluate.py` | Per-model evaluation (metrics, CM) |
| `evaluation/compare_models.py` | Side-by-side comparison |
| `evaluation/evaluation_metrics.ipynb` | Complete analysis notebook |
| `predict.py` | Inference on new images |
| `report/report.md` | Full project report |

Enjoy! 🎓
