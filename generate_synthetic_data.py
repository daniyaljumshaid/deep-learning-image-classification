"""
Synthetic data generator for Urdu Alphabet Recognition project.
Creates realistic grayscale alphabet images for demonstration.
"""
import cv2
import numpy as np
from pathlib import Path

# Urdu alphabet class names - All 32 major consonants
ALPHABET_CLASSES = [
    "Alif", "Ba", "Pa", "Ta", "Tha", "Thae", "Jeem", "Chay",
    "Ha", "Khah", "Dal", "Daal", "Dhal", "Ral", "Rra", "Zay",
    "Zhay", "Seen", "Sheen", "Saad", "Daad", "Tay", "Zae", "Ain",
    "Ghain", "Fa", "Qaf", "Kaaf", "Gaf", "Laam", "Meem", "Noon"
]

def create_synthetic_alphabet_image(class_idx, variation=0):
    """Create a simple synthetic alphabet image."""
    img = np.ones((128, 128), dtype=np.uint8) * 255
    thickness = 3 + variation % 2
    
    # Unique visual pattern for each Urdu alphabet
    if class_idx == 0:  # Alif - vertical line
        cv2.line(img, (64, 20), (64, 110), 50, thickness)
    elif class_idx == 1:  # Ba - curved bottom
        cv2.ellipse(img, (64, 80), (30, 30), 0, 0, 180, 50, thickness)
        cv2.line(img, (64, 50), (64, 110), 50, thickness)
    elif class_idx == 2:  # Pa - curved with 2 dots
        cv2.ellipse(img, (64, 70), (28, 25), 0, 0, 180, 50, thickness)
        cv2.line(img, (64, 45), (64, 95), 50, thickness)
        cv2.circle(img, (50, 105), 4, 50, -1)
        cv2.circle(img, (78, 105), 4, 50, -1)
    elif class_idx == 3:  # Ta - vertical with 2 dots
        cv2.line(img, (64, 30), (64, 90), 50, thickness)
        cv2.circle(img, (50, 105), 5, 50, -1)
        cv2.circle(img, (78, 105), 5, 50, -1)
    elif class_idx == 4:  # Tha - vertical with 1 dot
        cv2.line(img, (64, 30), (64, 95), 50, thickness)
        cv2.circle(img, (64, 105), 5, 50, -1)
    elif class_idx == 5:  # Thae - diagonal line
        cv2.line(img, (40, 110), (88, 30), 50, thickness)
    elif class_idx == 6:  # Jeem - S curve
        cv2.ellipse(img, (64, 60), (20, 25), 0, 0, 180, 50, thickness)
        cv2.ellipse(img, (64, 95), (20, 25), 0, 180, 360, 50, thickness)
    elif class_idx == 7:  # Chay - S curve with dot
        cv2.ellipse(img, (64, 60), (20, 25), 0, 0, 180, 50, thickness)
        cv2.ellipse(img, (64, 95), (20, 25), 0, 180, 360, 50, thickness)
        cv2.circle(img, (64, 35), 4, 50, -1)
    elif class_idx == 8:  # Ha - hook shape
        cv2.line(img, (40, 50), (88, 50), 50, thickness)
        cv2.line(img, (88, 50), (88, 100), 50, thickness)
    elif class_idx == 9:  # Khah - hook with dot
        cv2.line(img, (40, 50), (88, 50), 50, thickness)
        cv2.line(img, (88, 50), (88, 100), 50, thickness)
        cv2.circle(img, (45, 80), 4, 50, -1)
    elif class_idx == 10:  # Dal - semi-circle
        cv2.ellipse(img, (64, 75), (30, 25), 0, 0, 180, 50, thickness)
    elif class_idx == 11:  # Daal - semi-circle with dot
        cv2.ellipse(img, (64, 70), (30, 25), 0, 0, 180, 50, thickness)
        cv2.circle(img, (64, 100), 5, 50, -1)
    elif class_idx == 12:  # Dhal - diagonal with curve
        cv2.line(img, (45, 110), (83, 40), 50, thickness)
        cv2.ellipse(img, (70, 80), (15, 20), 0, 90, 270, 50, thickness)
    elif class_idx == 13:  # Ral - curved right
        cv2.ellipse(img, (70, 75), (25, 30), 0, 90, 270, 50, thickness)
    elif class_idx == 14:  # Rra - curved right with dot
        cv2.ellipse(img, (70, 70), (25, 30), 0, 90, 270, 50, thickness)
        cv2.circle(img, (65, 105), 4, 50, -1)
    elif class_idx == 15:  # Zay - curved left
        cv2.ellipse(img, (58, 75), (25, 30), 0, 270, 450, 50, thickness)
    elif class_idx == 16:  # Zhay - curved left with dot
        cv2.ellipse(img, (58, 70), (25, 30), 0, 270, 450, 50, thickness)
        cv2.circle(img, (63, 105), 4, 50, -1)
    elif class_idx == 17:  # Seen - wave pattern
        cv2.polylines(img, [np.array([[40, 70], [55, 60], [70, 70], [85, 60], [100, 70]], dtype=np.int32)], False, 50, thickness)
    elif class_idx == 18:  # Sheen - wave with dot
        cv2.polylines(img, [np.array([[40, 70], [55, 60], [70, 70], [85, 60], [100, 70]], dtype=np.int32)], False, 50, thickness)
        cv2.circle(img, (70, 100), 4, 50, -1)
    elif class_idx == 19:  # Saad - vertical with double dots
        cv2.line(img, (64, 35), (64, 95), 50, thickness)
        cv2.circle(img, (45, 105), 4, 50, -1)
        cv2.circle(img, (83, 105), 4, 50, -1)
        cv2.circle(img, (64, 115), 4, 50, -1)
    elif class_idx == 20:  # Daad - vertical with triple dots
        cv2.line(img, (64, 40), (64, 100), 50, thickness)
        cv2.circle(img, (40, 110), 3, 50, -1)
        cv2.circle(img, (64, 110), 3, 50, -1)
        cv2.circle(img, (88, 110), 3, 50, -1)
    elif class_idx == 21:  # Tay - angular shape
        pts = np.array([[40, 50], [88, 50], [76, 100]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 50, thickness)
    elif class_idx == 22:  # Zae - angular with dot
        pts = np.array([[40, 50], [88, 50], [76, 100]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 50, thickness)
        cv2.circle(img, (64, 110), 4, 50, -1)
    elif class_idx == 23:  # Ain - two humps
        cv2.ellipse(img, (50, 70), (18, 25), 0, 0, 180, 50, thickness)
        cv2.ellipse(img, (78, 70), (18, 25), 0, 0, 180, 50, thickness)
    elif class_idx == 24:  # Ghain - two humps with dot
        cv2.ellipse(img, (50, 65), (18, 25), 0, 0, 180, 50, thickness)
        cv2.ellipse(img, (78, 65), (18, 25), 0, 0, 180, 50, thickness)
        cv2.circle(img, (64, 105), 4, 50, -1)
    elif class_idx == 25:  # Fa - curve with stem
        cv2.ellipse(img, (64, 50), (20, 20), 0, 0, 360, 50, thickness)
        cv2.line(img, (64, 70), (64, 105), 50, thickness)
    elif class_idx == 26:  # Qaf - circle with dot below
        cv2.circle(img, (64, 60), 20, 50, thickness)
        cv2.circle(img, (64, 105), 5, 50, -1)
    elif class_idx == 27:  # Kaaf - inverted V
        pts = np.array([[40, 50], [64, 100], [88, 50]], dtype=np.int32)
        cv2.polylines(img, [pts], False, 50, thickness)
    elif class_idx == 28:  # Gaf - inverted V with dot
        pts = np.array([[40, 50], [64, 100], [88, 50]], dtype=np.int32)
        cv2.polylines(img, [pts], False, 50, thickness)
        cv2.circle(img, (64, 115), 4, 50, -1)
    elif class_idx == 29:  # Laam - tall vertical
        cv2.line(img, (64, 20), (64, 110), 50, thickness)
        cv2.ellipse(img, (64, 35), (25, 15), 0, 0, 180, 50, thickness)
    elif class_idx == 30:  # Meem - two circles
        cv2.circle(img, (50, 70), 18, 50, thickness)
        cv2.circle(img, (78, 70), 18, 50, thickness)
    else:  # Noon - circle with tail
        cv2.circle(img, (64, 60), 18, 50, thickness)
        cv2.line(img, (64, 78), (64, 105), 50, thickness)
    
    # Add noise for realism
    noise = np.random.normal(0, 5, img.shape)
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    
    return img

def generate_dataset(num_samples_per_class=20):
    """Generate synthetic dataset."""
    dataset_raw = Path("dataset/raw")
    dataset_raw.mkdir(parents=True, exist_ok=True)
    
    for class_idx, class_name in enumerate(ALPHABET_CLASSES):
        class_dir = dataset_raw / class_name
        class_dir.mkdir(exist_ok=True)
        
        for i in range(num_samples_per_class):
            img = create_synthetic_alphabet_image(class_idx, variation=i)
            cv2.imwrite(str(class_dir / f"sample_{i:03d}.png"), img)
            
        print(f"✓ Generated {num_samples_per_class} images for {class_name}")
    
    # Save labels file
    labels_file = Path("dataset/labels.txt")
    labels_file.write_text("\n".join(ALPHABET_CLASSES))
    print(f"✓ Saved labels to {labels_file}")

if __name__ == "__main__":
    generate_dataset(num_samples_per_class=16)
    print(f"\n✓ Synthetic dataset generation complete! ({len(ALPHABET_CLASSES) * 16} images total, {len(ALPHABET_CLASSES)} Urdu alphabet classes)")
