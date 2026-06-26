@echo off
REM Handwritten Urdu Alphabets Recognition Project - Automated Setup and Execution
REM This batch script automates the entire pipeline

setlocal enabledelayedexpansion

echo.
echo ============================================================================
echo  HANDWRITTEN URDU ALPHABETS RECOGNITION SYSTEM - AUTOMATED EXECUTION
echo ============================================================================
echo.

REM Find Python installation
for /f "delims=" %%A in ('where python 2^>nul') do (
    set "PYTHON=%%A"
    goto :found_python
)

for /f "delims=" %%A in ('where python3 2^>nul') do (
    set "PYTHON=%%A"
    goto :found_python
)

echo ERROR: Python not found in PATH
echo Please install Python from https://www.python.org
echo Make sure to check "Add Python to PATH" during installation
pause
exit /b 1

:found_python
echo Found Python: !PYTHON!
echo.

REM Install dependencies
echo [1/9] Installing dependencies...
call !PYTHON! -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo OK - Dependencies installed
echo.

REM Generate synthetic data
echo [2/9] Generating synthetic dataset...
call !PYTHON! generate_synthetic_data.py
if errorlevel 1 (
    echo ERROR: Failed to generate synthetic data
    pause
    exit /b 1
)
echo OK - Synthetic data generated
echo.

REM Preprocessing
echo [3/9] Preprocessing images...
call !PYTHON! preprocessing/prepare_dataset.py
if errorlevel 1 (
    echo ERROR: Failed to preprocess images
    pause
    exit /b 1
)
echo OK - Images preprocessed
echo.

REM Dataset splitting
echo [4/9] Splitting dataset...
call !PYTHON! preprocessing/split_dataset.py
if errorlevel 1 (
    echo ERROR: Failed to split dataset
    pause
    exit /b 1
)
echo OK - Dataset split
echo.

REM Train CNN
echo [5/9] Training CNN model (this may take a few minutes)...
call !PYTHON! training/train_cnn.py --epochs 15 --batch_size 16
if errorlevel 1 (
    echo ERROR: Failed to train CNN
    pause
    exit /b 1
)
echo OK - CNN trained
echo.

REM Train Transfer Learning
echo [6/9] Training Transfer Learning model...
call !PYTHON! training/train_transfer.py --epochs 12 --warmup_epochs 5 --batch_size 16
if errorlevel 1 (
    echo ERROR: Failed to train transfer model
    pause
    exit /b 1
)
echo OK - Transfer model trained
echo.

REM Evaluate CNN
echo [7/9] Evaluating CNN model...
call !PYTHON! evaluation/evaluate.py --model_path models/cnn_best.keras --model_name cnn
if errorlevel 1 (
    echo ERROR: Failed to evaluate CNN
    pause
    exit /b 1
)
echo OK - CNN evaluated
echo.

REM Evaluate Transfer
echo [8/9] Evaluating Transfer model...
call !PYTHON! evaluation/evaluate.py --model_path models/transfer_best.keras --model_name transfer
if errorlevel 1 (
    echo ERROR: Failed to evaluate transfer model
    pause
    exit /b 1
)
echo OK - Transfer model evaluated
echo.

REM Compare models
echo [9/9] Comparing models...
call !PYTHON! evaluation/compare_models.py
if errorlevel 1 (
    echo ERROR: Failed to compare models
    pause
    exit /b 1
)
echo OK - Models compared
echo.

echo ============================================================================
echo  PROJECT EXECUTION COMPLETE!
echo ============================================================================
echo.
echo Generated outputs:
echo   - dataset/processed/          : Preprocessed images
echo   - models/                     : Trained model weights
echo   - results/cnn/                : CNN evaluation results
echo   - results/transfer/           : Transfer learning results
echo   - results/comparison.csv      : Model comparison table
echo   - results/comparison.png      : Comparison charts
echo.
echo Next steps:
echo   1. Open evaluation/evaluation_metrics.ipynb in Jupyter
echo   2. Run all cells to see detailed analysis
echo   3. Review results/ folder for visualizations
echo   4. Check report/report.md for full documentation
echo.
pause
