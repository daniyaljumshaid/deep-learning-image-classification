"""
Batch character detection and prediction from a single image with multiple characters.
This script detects individual characters in an image and predicts each one separately.

IMPORTANT: Character Detection vs Recognition
=============================================
- The script detects ALL contours (connected regions) in the image
- This includes: main characters, diacritical marks (dots), noise, and image artifacts
- For example, character "Ta" (ت) = 1 letter but 3 contours (main + 2 dots)
- Therefore: 20 written alphabets may result in 46-50 detected contours
- The script merges nearby boxes to group diacritics with main characters
- Final predictions reflect merged character groups, not raw contours

If you see more predictions than expected:
- Check if characters have dots or curves (diacritics)
- Some predictions will have lower confidence (they're partial features)
- Only high-confidence predictions represent actual character recognition
"""

import cv2
import numpy as np
import tensorflow as tf
import argparse
from pathlib import Path
from preprocessing.image_ops import preprocess_for_model
from config import IMG_SIZE, USE_GRAYSCALE

def merge_nearby_boxes(bboxes, distance_threshold=30):
    """
    Merge bounding boxes that are very close (likely same character + diacritics).
    
    Args:
        bboxes: List of (x, y, w, h) bounding boxes
        distance_threshold: Max distance to consider boxes as same character
        
    Returns:
        Merged list of bounding boxes
    """
    if not bboxes:
        return []
    
    merged = []
    used = set()
    
    for i, (x1, y1, w1, h1) in enumerate(bboxes):
        if i in used:
            continue
        
        # Start a group with current box
        min_x, max_x = x1, x1 + w1
        min_y, max_y = y1, y1 + h1
        
        # Find nearby boxes and merge
        for j, (x2, y2, w2, h2) in enumerate(bboxes):
            if j <= i or j in used:
                continue
            
            # Check if boxes are close
            dist_x = min(abs(x1 - (x2 + w2)), abs((x1 + w1) - x2))
            dist_y = min(abs(y1 - (y2 + h2)), abs((y1 + h1) - y2))
            
            if dist_x < distance_threshold and dist_y < distance_threshold:
                # Merge boxes
                min_x = min(min_x, x2)
                max_x = max(max_x, x2 + w2)
                min_y = min(min_y, y2)
                max_y = max(max_y, y2 + h2)
                used.add(j)
        
        # Add merged box
        merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
    
    return merged

def detect_characters(image_path, min_area=100, merge_boxes=True):
    """
    Detect individual characters in an image using contour detection.
    
    Args:
        image_path: Path to image with multiple characters
        min_area: Minimum area to consider as a character
        merge_boxes: Whether to merge nearby boxes (diacritics with main characters)
        
    Returns:
        List of (x, y, w, h) bounding boxes for each character
    """
    # Read image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Preprocess: threshold to binary
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Get bounding boxes
    all_bboxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        
        # Filter by minimum area
        if area > min_area:
            all_bboxes.append((x, y, w, h))
    
    # Sort by position (left to right, top to bottom)
    all_bboxes = sorted(all_bboxes, key=lambda b: (b[1], b[0]))
    
    # Merge nearby boxes if enabled
    if merge_boxes:
        bboxes = merge_nearby_boxes(all_bboxes, distance_threshold=25)
    else:
        bboxes = all_bboxes
    
    return bboxes, image, len(all_bboxes)

def crop_character(image, bbox, padding=10):
    """Crop a character region from image with padding."""
    x, y, w, h = bbox
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(image.shape[1], x + w + padding)
    y_end = min(image.shape[0], y + h + padding)
    
    return image[y_start:y_end, x_start:x_end]

def predict_batch_characters(image_path, model_path, labels_path="dataset/labels.txt"):
    """
    Detect and predict all characters in an image.
    """
    print(f"\n{'='*60}")
    print(f"BATCH CHARACTER RECOGNITION")
    print(f"{'='*60}")
    print(f"Image: {image_path}")
    print(f"Model: {model_path}\n")
    
    # Load model
    model = tf.keras.models.load_model(str(model_path))
    input_channels = model.input_shape[-1]
    
    # Load labels
    labels_path = Path(labels_path)
    if labels_path.exists():
        labels = [line.strip() for line in labels_path.read_text().splitlines() if line.strip()]
    else:
        print("Warning: labels.txt not found. Using default labels.")
        labels = [
            "Alif", "Ba", "Pa", "Ta", "Tha", "Thae", "Jeem", "Chay",
            "Ha", "Khah", "Dal", "Daal", "Dhal", "Ral", "Rra", "Zay",
            "Zhay", "Seen", "Sheen", "Saad", "Daad", "Tay", "Zae", "Ain",
            "Ghain", "Fa", "Qaf", "Kaaf", "Gaf", "Laam", "Meem", "Noon"
        ]
    
    # Detect characters
    print("Detecting characters in image...")
    bboxes, image, num_all_contours = detect_characters(image_path, min_area=50, merge_boxes=True)
    print(f"Raw contours detected: {num_all_contours} (includes diacritics, dots, noise)")
    print(f"After merging nearby boxes: {len(bboxes)} characters")
    print(f"\nNote: Some contours are diacritical marks (dots, curves) or image artifacts.")
    print(f"These are merged with their main character for final prediction.\n")
    
    if len(bboxes) == 0:
        print("No characters detected in image. Try adjusting image quality or contrast.")
        return
    
    # Predict each character
    results = []
    print(f"{'#':<3} {'Predicted':<12} {'Confidence':<12} {'Position':<20}")
    print("-" * 50)
    
    for idx, bbox in enumerate(bboxes, 1):
        # Crop character
        char_image = crop_character(image, bbox, padding=5)
        
        if char_image.size == 0:
            print(f"{idx:<3} {'ERROR':<12} {'N/A':<12} {'Invalid crop':<20}")
            continue
        
        # Preprocess for model
        try:
            char_image_resized = cv2.resize(char_image, IMG_SIZE)
            char_image_norm = char_image_resized.astype(np.float32) / 255.0
            
            if USE_GRAYSCALE and input_channels == 3:
                char_image_norm = np.stack([char_image_norm] * 3, axis=-1)
            elif input_channels == 1 and len(char_image_norm.shape) == 2:
                char_image_norm = np.expand_dims(char_image_norm, axis=-1)
            
            # Predict
            char_image_batch = np.expand_dims(char_image_norm, axis=0)
            probs = model.predict(char_image_batch, verbose=0)[0]
            
            pred_idx = int(np.argmax(probs))
            confidence = float(np.max(probs))
            predicted_label = labels[pred_idx] if pred_idx < len(labels) else "UNKNOWN"
            
            x, y, w, h = bbox
            position = f"({x}, {y})"
            
            print(f"{idx:<3} {predicted_label:<12} {confidence:.4f}       {position:<20}")
            results.append({
                "idx": idx,
                "label": predicted_label,
                "confidence": confidence,
                "bbox": bbox
            })
        except Exception as e:
            print(f"{idx:<3} {'ERROR':<12} {'N/A':<12} {str(e)[:20]:<20}")
    
    print("-" * 50)
    print(f"\nTotal characters predicted: {len(results)}")
    print(f"Average confidence: {np.mean([r['confidence'] for r in results]):.4f}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict multiple characters in a single image")
    parser.add_argument("--image_path", required=True, help="Path to image with multiple characters")
    parser.add_argument("--model_path", default="models/cnn_best.keras", help="Path to trained model")
    parser.add_argument("--labels_path", default="dataset/labels.txt", help="Path to labels file")
    
    args = parser.parse_args()
    
    predict_batch_characters(
        image_path=args.image_path,
        model_path=args.model_path,
        labels_path=args.labels_path
    )
