import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import shutil
import sys

# Configuration - FIXED PATH
BASE_DIR = Path("/home/aryan/Desktop/css")  # Your project root
DATA_DIR = BASE_DIR / "data" / "processed"  # Your dataset from Part 1
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 30

print("🚀 Starting Model Training using generated dataset...")
print("=" * 60)
print(f"📁 Dataset directory: {DATA_DIR}")
print(f"📊 Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"🎯 Epochs: {EPOCHS}")
print("=" * 60)

# Check if dataset exists
if not DATA_DIR.exists():
    print(f"❌ ERROR: Dataset not found at {DATA_DIR}")
    print("\nPlease make sure you've run Part 1 first:")
    print("  cd /home/aryan/Desktop/css")
    print("  python main.py --class_a data/raw/class_a/your_face.jpg --class_b data/raw/class_b/professor.jpg --num_samples 500")
    sys.exit(1)

def load_split(split_name):
    """Load images from a specific split (train/val/test)"""
    images = []
    labels = []
    split_dir = DATA_DIR / split_name
    
    if not split_dir.exists():
        print(f"⚠️ Warning: {split_dir} not found!")
        return np.array([]), np.array([])
    
    for class_name in ['class_a', 'class_b']:
        class_dir = split_dir / class_name
        if class_dir.exists():
            img_files = list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg'))
            print(f"   Found {len(img_files)} images in {split_dir}/{class_name}")
            
            for img_path in img_files:
                img = cv2.imread(str(img_path))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    images.append(img)
                    labels.append(0 if class_name == 'class_a' else 1)
    
    return np.array(images), np.array(labels)

# Load all splits
print("\n📸 Loading dataset from Part 1...")
print(f"   Looking in: {DATA_DIR}")

train_images, train_labels = load_split('train')
val_images, val_labels = load_split('val')
test_images, test_labels = load_split('test')

print(f"\n📊 Dataset statistics:")
print(f"   Training: {len(train_images)} images")
print(f"   Validation: {len(val_images)} images")
print(f"   Test: {len(test_images)} images")

if len(train_images) == 0:
    print("\n❌ No training data found!")
    print("\nPlease check:")
    print(f"   1. Dataset exists at: {DATA_DIR}")
    print(f"   2. Run: ls -la {DATA_DIR}/train/class_a/")
    print(f"   3. If empty, run Part 1 again:")
    print("      cd /home/aryan/Desktop/css")
    print("      python main.py --class_a data/raw/class_a/your_face.jpg --class_b data/raw/class_b/professor.jpg --num_samples 500")
    sys.exit(1)

# Normalize
train_images = train_images / 255.0
val_images = val_images / 255.0
test_images = test_images / 255.0

# Count class distribution
train_class_a = sum(1 for l in train_labels if l == 0)
train_class_b = sum(1 for l in train_labels if l == 1)
print(f"   Class distribution - Class A: {train_class_a}, Class B: {train_class_b}")

# Build Model
print("\n🏗️ Building CNN model...")

# Clear any previous session
tf.keras.backend.clear_session()

model = keras.Sequential([
    keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),  # Explicit input layer
    
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.BatchNormalization(),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.BatchNormalization(),
    
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.BatchNormalization(),
    
    layers.Conv2D(256, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# Train
print("\n🎯 Training model...")
history = model.fit(
    train_images, train_labels,
    validation_data=(val_images, val_labels),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

# Evaluate
print("\n📊 Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"   Test Accuracy: {test_acc:.4f}")

# Make predictions for report
predictions = model.predict(test_images)
predicted_classes = (predictions > 0.5).astype(int).flatten()

print("\n📈 Classification Report:")
print(classification_report(test_labels, predicted_classes, 
                          target_names=['Class A', 'Class B']))

# Confusion Matrix
cm = confusion_matrix(test_labels, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Class A', 'Class B'],
            yticklabels=['Class A', 'Class B'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('../confusion_matrix.png')
print("   ✅ Confusion matrix saved to confusion_matrix.png")

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history['accuracy'], label='Training')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()

ax2.plot(history.history['loss'], label='Training')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()

plt.tight_layout()
plt.savefig('../training_history.png')
print("   ✅ Training history saved to training_history.png")

# Save the model in multiple formats
print("\n💾 Saving models...")

# 1. Save as TensorFlow Lite (for Android)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save to project root
with open('../face_classifier.tflite', 'wb') as f:
    f.write(tflite_model)
print("   ✅ face_classifier.tflite saved to project root")

# 2. Save full Keras model
model.save('../face_classifier.h5')
print("   ✅ face_classifier.h5 saved to project root")

# 3. Also save a copy for the Android app
android_assets_dir = Path('../android_app/app/src/main/assets')
android_assets_dir.mkdir(parents=True, exist_ok=True)
shutil.copy('../face_classifier.tflite', android_assets_dir / 'face_classifier.tflite')
print(f"   ✅ Copied to Android assets: {android_assets_dir}")

# Save metadata
metadata = {
    'image_size': IMG_SIZE,
    'epochs': EPOCHS,
    'batch_size': BATCH_SIZE,
    'test_accuracy': float(test_acc),
    'num_train_samples': int(len(train_images)),
    'num_val_samples': int(len(val_images)),
    'num_test_samples': int(len(test_images)),
    'class_distribution': {
        'train': {'class_a': train_class_a, 'class_b': train_class_b}
    }
}

with open('../model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print("   ✅ model_metadata.json saved")

print("\n✨ Training complete!")
print("📁 Files generated:")
print("   - face_classifier.tflite (for Android app)")
print("   - face_classifier.h5 (full model)")
print("   - model_metadata.json")
print("   - confusion_matrix.png")
print("   - training_history.png")