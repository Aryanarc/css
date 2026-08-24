import os
import argparse
from pathlib import Path
from src.generative_model import SingleImageGAN
from src.augmentations import FaceAugmentationPipeline
from src.dataset_builder import DatasetBuilder
from src.utils import load_and_preprocess_image, verify_dataset_integrity
import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser(description='Generate Face Dataset from Single Image')
    parser.add_argument('--class_a', type=str, required=True, help='Path to Class A image (your face)')
    parser.add_argument('--class_b', type=str, required=True, help='Path to Class B image (professor)')
    parser.add_argument('--num_samples', type=int, default=500, help='Number of samples per class')
    parser.add_argument('--output_dir', type=str, default='data/', help='Output directory')
    parser.add_argument('--skip_gan', action='store_true', help='Skip GAN and only use augmentations (faster)')
    
    args = parser.parse_args()
    
    print("🚀 Starting Face Dataset Generation...")
    print("=" * 60)
    print(f"📁 Output directory: {args.output_dir}")
    print(f"📊 Samples per class: {args.num_samples}")
    print(f"🎨 GAN: {'SKIPPED' if args.skip_gan else 'ENABLED'}")
    print("=" * 60)
    
    # Create output directories
    output_dir = Path(args.output_dir)
    processed_dir = output_dir / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load images
    print("\n📸 Loading images...")
    img_a = load_and_preprocess_image(args.class_a, target_size=(128, 128))
    img_b = load_and_preprocess_image(args.class_b, target_size=(128, 128))
    
    if img_a is None or img_b is None:
        print("❌ Failed to load images. Exiting.")
        return
    
    print(f"   ✅ Class A: {args.class_a} ({img_a.shape})")
    print(f"   ✅ Class B: {args.class_b} ({img_b.shape})")
    
    all_class_a_images = []
    all_class_b_images = []
    
    # Step 2: Generate synthetic variations using GAN (if not skipped)
    if not args.skip_gan:
        print("\n🎨 Generating synthetic variations using GAN...")
        print("   ⚠️  This will take 5-10 minutes for 250 images per class...")
        gan = SingleImageGAN(latent_dim=100, image_size=128)
        
        # Generate GAN variations
        gan_a_dir = processed_dir / 'class_a_gan'
        gan_b_dir = processed_dir / 'class_b_gan'
        gan_a_dir.mkdir(parents=True, exist_ok=True)
        gan_b_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate half from GAN
        gan_count = args.num_samples // 2
        print(f"\n   🔄 Generating {gan_count} GAN variations for Class A...")
        print("   ⏳ Training GAN (this is the slow part, please wait)...")
        gan_variations_a = gan.generate(img_a, num_samples=gan_count)
        
        print(f"\n   🔄 Generating {gan_count} GAN variations for Class B...")
        print("   ⏳ Training GAN (this is the slow part, please wait)...")
        gan_variations_b = gan.generate(img_b, num_samples=gan_count)
        
        # Save GAN images
        print("\n   💾 Saving GAN images...")
        gan_a_paths = []
        for idx, img in enumerate(gan_variations_a):
            path = gan_a_dir / f'gan_{idx:04d}.png'
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            gan_a_paths.append(str(path))
        
        gan_b_paths = []
        for idx, img in enumerate(gan_variations_b):
            path = gan_b_dir / f'gan_{idx:04d}.png'
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            gan_b_paths.append(str(path))
        
        print(f"   ✅ Saved {len(gan_a_paths)} GAN images for Class A")
        print(f"   ✅ Saved {len(gan_b_paths)} GAN images for Class B")
        
        all_class_a_images.extend(gan_a_paths)
        all_class_b_images.extend(gan_b_paths)
    else:
        print("\n⏭️  Skipping GAN generation (--skip_gan flag used)")
    
    # Step 3: Apply conventional augmentations
    print("\n🔄 Applying conventional augmentations...")
    augmenter = FaceAugmentationPipeline(image_size=(128, 128))
    
    aug_count = args.num_samples - len(all_class_a_images)
    aug_a_dir = processed_dir / 'class_a_aug'
    aug_b_dir = processed_dir / 'class_b_aug'
    
    print(f"\n   📸 Generating {aug_count} augmentations for Class A...")
    class_a_aug = augmenter.augment_dataset(args.class_a, aug_count, str(aug_a_dir))
    
    print(f"\n   📸 Generating {aug_count} augmentations for Class B...")
    class_b_aug = augmenter.augment_dataset(args.class_b, aug_count, str(aug_b_dir))
    
    all_class_a_images.extend(class_a_aug)
    all_class_b_images.extend(class_b_aug)
    
    print(f"\n   ✅ Total Class A images: {len(all_class_a_images)}")
    print(f"   ✅ Total Class B images: {len(all_class_b_images)}")
    
    # Step 4: Build dataset with 80/10/10 split
    print("\n📊 Building dataset with 80/10/10 split...")
    builder = DatasetBuilder()
    dataset = builder.build_dataset(all_class_a_images, all_class_b_images)
    
    # Step 5: Verify dataset
    print("\n✅ Verifying dataset integrity...")
    is_valid, message = verify_dataset_integrity(processed_dir)
    
    if is_valid:
        print("✅ Dataset generated successfully!")
        print(f"📁 Dataset saved to: {processed_dir}")
        print("\n📊 Dataset statistics:")
        print(f"   - Train: {dataset['train'][1].count(0)} class A, {dataset['train'][1].count(1)} class B")
        print(f"   - Val: {dataset['val'][1].count(0)} class A, {dataset['val'][1].count(1)} class B")
        print(f"   - Test: {dataset['test'][1].count(0)} class A, {dataset['test'][1].count(1)} class B")
    else:
        print(f"❌ Dataset verification failed: {message}")
    
    print("\n" + "=" * 60)
    print("✨ DONE! Your dataset is ready.")
    print("📝 Next steps:")
    print("   1. Push to GitHub with tag v1.0-dataset")
    print("   2. Write report discussing synthetic data limitations")

if __name__ == "__main__":
    main()