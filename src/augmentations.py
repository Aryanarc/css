import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from tqdm import tqdm
from pathlib import Path

class FaceAugmentationPipeline:
    def __init__(self, image_size=(128, 128)):
        self.image_size = image_size
        
        self.train_aug = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT, p=0.8),
            A.HorizontalFlip(p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.RandomScale(scale_limit=0.1, p=0.3),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.5),
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.val_aug = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def augment_image(self, image, num_augmentations=500):
        """Generate augmented images from a single image"""
        augmented_images = []
        for _ in tqdm(range(num_augmentations), desc="Applying augmentations"):
            aug = self.train_aug(image=image)
            augmented_images.append(aug['image'])
        return augmented_images
    
    def augment_dataset(self, image_path, num_samples=500, output_dir='data/processed/'):
        """Full augmentation pipeline with saving"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        augmented = self.augment_image(image, num_samples)
        
        saved_paths = []
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        for idx, img_tensor in enumerate(augmented):
            save_path = output_path / f'img_{idx:04d}.png'
            
            img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
            img_np = (img_np * std + mean) * 255.0
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            
            cv2.imwrite(str(save_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
            saved_paths.append(str(save_path))
        
        return saved_paths