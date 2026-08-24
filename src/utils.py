import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """Load and preprocess a single image"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0  # Normalize to [0, 1]
    return img

def visualize_augmentations(original, augmented, num_samples=8):
    """Visualize original vs augmented images"""
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    
    for i in range(7):
        row = (i + 1) // 4
        col = (i + 1) % 4
        axes[row, col].imshow(augmented[i])
        axes[row, col].set_title(f'Aug {i+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def verify_dataset_integrity(dataset_dir):
    """Verify dataset structure and integrity"""
    required_dirs = ['train', 'val', 'test']
    required_classes = ['class_a', 'class_b']
    
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_dir, dir_name)
        if not os.path.exists(dir_path):
            return False, f"Missing directory: {dir_name}"
        
        for class_name in required_classes:
            class_path = os.path.join(dir_path, class_name)
            if not os.path.exists(class_path):
                return False, f"Missing class: {class_name} in {dir_name}"
            
            # Check if there are images
            images = [f for f in os.listdir(class_path) 
                     if f.endswith(('.png', '.jpg', '.jpeg'))]
            if len(images) == 0:
                return False, f"No images in {class_path}"
    
    return True, "Dataset integrity verified"