import os
import cv2
from pathlib import Path

print("🔍 Testing setup...")
print("=" * 50)

# Check if images exist
class_a_path = "data/raw/class_a/your_face.jpg"
class_b_path = "data/raw/class_b/professor_face.jpg"

print(f"Checking Class A: {class_a_path}")
if os.path.exists(class_a_path):
    print(f"  ✅ File exists: {os.path.getsize(class_a_path)} bytes")
    img = cv2.imread(class_a_path)
    if img is not None:
        print(f"  ✅ Image loaded: {img.shape}")
    else:
        print(f"  ❌ Failed to load image")
else:
    print(f"  ❌ File not found!")

print(f"\nChecking Class B: {class_b_path}")
if os.path.exists(class_b_path):
    print(f"  ✅ File exists: {os.path.getsize(class_b_path)} bytes")
    img = cv2.imread(class_b_path)
    if img is not None:
        print(f"  ✅ Image loaded: {img.shape}")
    else:
        print(f"  ❌ Failed to load image")
else:
    print(f"  ❌ File not found!")

print("\n" + "=" * 50)
print("Checking imports...")
try:
    from src.generative_model import SingleImageGAN
    print("  ✅ SingleImageGAN imported")
except Exception as e:
    print(f"  ❌ Import error: {e}")

try:
    from src.augmentations import FaceAugmentationPipeline
    print("  ✅ FaceAugmentationPipeline imported")
except Exception as e:
    print(f"  ❌ Import error: {e}")

try:
    from src.dataset_builder import DatasetBuilder
    print("  ✅ DatasetBuilder imported")
except Exception as e:
    print(f"  ❌ Import error: {e}")

try:
    from src.utils import load_and_preprocess_image, verify_dataset_integrity
    print("  ✅ utils imported")
except Exception as e:
    print(f"  ❌ Import error: {e}")