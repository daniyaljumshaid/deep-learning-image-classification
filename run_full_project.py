"""
Complete project runner - orchestrates all pipeline steps.
Run this script to execute the entire ML project from data generation to evaluation.
"""
import sys
import time
from pathlib import Path

def main():
    project_dir = Path(__file__).parent
    sys.path.insert(0, str(project_dir))
    
    print("=" * 70)
    print("HANDWRITTEN URDU ALPHABETS RECOGNITION SYSTEM - COMPLETE RUN")
    print("=" * 70)
    
    # Step 1: Generate synthetic data
    print("\n[1/6] Generating synthetic dataset...")
    try:
        from generate_synthetic_data import generate_dataset
        generate_dataset(num_samples_per_class=16)
        print("✓ Step 1 complete: Dataset generated (512 images, 32 Urdu alphabets)")
    except Exception as e:
        print(f"✗ Step 1 failed: {e}")
        return False
    
    # Step 2: Preprocessing
    print("\n[2/6] Preprocessing images...")
    try:
        from preprocessing.prepare_dataset import preprocess_dataset
        preprocess_dataset(overwrite=False)
        print("✓ Step 2 complete: Images preprocessed")
    except Exception as e:
        print(f"✗ Step 2 failed: {e}")
        return False
    
    # Step 3: Dataset splitting
    print("\n[3/6] Splitting dataset into train/val/test...")
    try:
        from preprocessing.split_dataset import main as split_main
        split_main()
        print("✓ Step 3 complete: Dataset split")
    except Exception as e:
        print(f"✗ Step 3 failed: {e}")
        return False
    
    # Step 4: Train CNN
    print("\n[4/6] Training CNN model...")
    try:
        from training.train_cnn import main as train_cnn_main
        sys.argv = ["train_cnn.py", "--epochs", "18", "--batch_size", "16"]
        train_cnn_main()
        print("✓ Step 4 complete: CNN trained")
    except Exception as e:
        print(f"✗ Step 4 failed: {e}")
        return False
    
    # Step 5: Train Transfer Learning
    print("\n[5/6] Training Transfer Learning model...")
    try:
        from training.train_transfer import main as train_transfer_main
        sys.argv = ["train_transfer.py", "--epochs", "15", "--warmup_epochs", "5", "--batch_size", "16"]
        train_transfer_main()
        print("✓ Step 5 complete: Transfer model trained")
    except Exception as e:
        print(f"✗ Step 5 failed: {e}")
        return False
    
    # Step 6: Evaluate both models
    print("\n[6/6] Evaluating models...")
    try:
        from evaluation.evaluate import main as eval_cnn
        sys.argv = ["evaluate.py", "--model_path", "models/cnn_best.keras", "--model_name", "cnn"]
        eval_cnn()
        
        from evaluation.evaluate import main as eval_transfer
        sys.argv = ["evaluate.py", "--model_path", "models/transfer_best.keras", "--model_name", "transfer"]
        eval_transfer()
        
        from evaluation.compare_models import main as compare_main
        compare_main()
        
        print("✓ Step 6 complete: Models evaluated and compared")
    except Exception as e:
        print(f"✗ Step 6 failed: {e}")
        return False
    
    print("\n" + "=" * 70)
    print("✓ PROJECT EXECUTION COMPLETE!")
    print("=" * 70)
    print("\nGenerated outputs:")
    print("  - results/cnn/: CNN evaluation metrics, confusion matrix, plots")
    print("  - results/transfer/: Transfer learning evaluation metrics")
    print("  - results/comparison.csv: Side-by-side model comparison")
    print("  - results/comparison.png: Comparison visualization")
    print("\nNext: Open evaluation/evaluation_metrics.ipynb for detailed analysis")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
