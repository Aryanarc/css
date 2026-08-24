import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
from pathlib import Path

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """Load and preprocess a single image"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img / 255.0
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

def visualize_augmentations(original, augmented, num_samples=8):
    """Visualize original vs augmented images"""
    if original is None or len(augmented) == 0:
        print("No images to visualize")
        return
    
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    
    num_to_show = min(7, len(augmented))
    for i in range(num_to_show):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if hasattr(augmented[i], 'permute'):
            img_np = augmented[i].permute(1, 2, 0).cpu().numpy()
        else:
            img_np = augmented[i]
        
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        
        axes[row, col].imshow(img_np)
        axes[row, col].set_title(f'Aug {i+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def verify_dataset_integrity(dataset_dir):
    """Verify dataset structure and integrity"""
    dataset_dir = Path(dataset_dir)
    required_dirs = ['train', 'val', 'test']
    required_classes = ['class_a', 'class_b']
    
    if not dataset_dir.exists():
        return False, f"Dataset directory not found: {dataset_dir}"
    
    for dir_name in required_dirs:
        dir_path = dataset_dir / dir_name
        if not dir_path.exists():
            return False, f"Missing directory: {dir_name}"
        
        for class_name in required_classes:
            class_path = dir_path / class_name
            if not class_path.exists():
                return False, f"Missing class: {class_name} in {dir_name}"
            
            images = [f for f in os.listdir(class_path) 
                     if f.endswith(('.png', '.jpg', '.jpeg'))]
            if len(images) == 0:
                return False, f"No images in {class_path}"
            
            try:
                test_img = cv2.imread(str(class_path / images[0]))
                if test_img is None:
                    return False, f"Corrupt image: {images[0]}"
            except Exception as e:
                return False, f"Error reading {images[0]}: {e}"
    
    return True, "Dataset integrity verified"