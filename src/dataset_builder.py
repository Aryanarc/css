import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import json
import hashlib
from tqdm import tqdm

class DatasetBuilder:
    def __init__(self, base_dir='data/'):
        self.base_dir = Path(base_dir)
        self.processed_dir = self.base_dir / 'processed'
        self.train_dir = self.processed_dir / 'train'
        self.val_dir = self.processed_dir / 'val'
        self.test_dir = self.processed_dir / 'test'
        
        # Create directories
        for dir_path in [self.train_dir, self.val_dir, self.test_dir]:
            for class_name in ['class_a', 'class_b']:
                (dir_path / class_name).mkdir(parents=True, exist_ok=True)
        
        self.class_map = {'class_a': 0, 'class_b': 1}
    
    def build_dataset(self, class_a_images, class_b_images, seed=42):
        """
        Build dataset with 80/10/10 split
        """
        # Generate labels
        class_a_labels = [0] * len(class_a_images)
        class_b_labels = [1] * len(class_b_images)
        
        # Combine
        all_images = class_a_images + class_b_images
        all_labels = class_a_labels + class_b_labels
        
        # First split: train (80%) vs temp (20%)
        X_train, X_temp, y_train, y_temp = train_test_split(
            all_images, all_labels, 
            test_size=0.2, 
            random_state=seed,
            stratify=all_labels
        )
        
        # Second split: val (10%) vs test (10%) from temp
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            random_state=seed,
            stratify=y_temp
        )
        
        # Copy files to respective directories
        self._copy_files(X_train, y_train, self.train_dir)
        self._copy_files(X_val, y_val, self.val_dir)
        self._copy_files(X_test, y_test, self.test_dir)
        
        # Save metadata
        self._save_metadata(X_train, y_train, X_val, y_val, X_test, y_test)
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
    
    def _copy_files(self, images, labels, target_dir):
        """Copy images to target directory with proper class folders"""
        for img_path, label in tqdm(zip(images, labels), total=len(images), desc=f"Copying to {target_dir.name}"):
            try:
                class_name = 'class_a' if label == 0 else 'class_b'
                dest_dir = target_dir / class_name
                dest_path = dest_dir / Path(img_path).name
                
                shutil.copy2(img_path, dest_path)
            except Exception as e:
                print(f"Warning: Could not copy {img_path}: {e}")
    
    def _save_metadata(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Save dataset metadata"""
        metadata = {
            'train_size': len(X_train),
            'val_size': len(X_val),
            'test_size': len(X_test),
            'class_distribution': {
                'train': {'class_a': sum(1 for y in y_train if y == 0),
                         'class_b': sum(1 for y in y_train if y == 1)},
                'val': {'class_a': sum(1 for y in y_val if y == 0),
                       'class_b': sum(1 for y in y_val if y == 1)},
                'test': {'class_a': sum(1 for y in y_test if y == 0),
                        'class_b': sum(1 for y in y_test if y == 1)}
            }
        }
        
        with open(self.processed_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

def create_dataset_hash(dataset_dir):
    """Create SHA-256 hash for dataset reproducibility"""
    hash_sha256 = hashlib.sha256()
    
    for root, dirs, files in os.walk(dataset_dir):
        for file in sorted(files):
            if file.endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'rb') as f:
                        hash_sha256.update(f.read())
                except Exception as e:
                    print(f"Warning: Could not hash {file_path}: {e}")
    
    return hash_sha256.hexdigest()