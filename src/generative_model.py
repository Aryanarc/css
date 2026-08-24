import torch
import torch.nn as nn
import numpy as np
import cv2
from tqdm import tqdm
import random

class SingleImageGAN(nn.Module):
    """Simplified GAN for single image generation"""
    def __init__(self, latent_dim=100, image_size=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.image_flat = image_size * image_size * 3
        
        # Generator - removed BatchNorm to work with batch size 1
        self.generator = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.image_flat),
            nn.Tanh()
        )
        
        # Discriminator
        self.discriminator = nn.Sequential(
            nn.Linear(self.image_flat, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def generate(self, img, num_samples=500, epochs=50):
        """Generate synthetic variations from single image"""
        # Convert image to tensor
        if isinstance(img, np.ndarray):
            # Ensure correct shape and range
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            
            # Preprocess
            img_tensor = self._preprocess_image(img)
        else:
            img_tensor = img
        
        # Train GAN on this single image
        print(f"   Training GAN for {epochs} epochs...")
        self.train_gan(img_tensor, epochs=epochs)
        
        # Generate variations
        variations = []
        self.generator.eval()
        
        with torch.no_grad():
            for i in tqdm(range(num_samples), desc="   Generating"):
                # Sample random latent vector with variation
                z = torch.randn(1, self.latent_dim).to(self.device)
                
                # Add controlled perturbation for variation
                style_noise = torch.randn(1, self.latent_dim).to(self.device) * 0.1
                z = z + style_noise
                
                # Generate image
                gen_img = self.generator(z)
                gen_img = gen_img.view(self.image_size, self.image_size, 3).cpu().numpy()
                
                # Apply post-processing variations
                gen_img = self._apply_variations(gen_img)
                
                variations.append(gen_img)
        
        return variations
    
    def generate_variations(self, reference_img, num_samples=500):
        """Alias for generate() method - for compatibility"""
        return self.generate(reference_img, num_samples)
    
    def train_gan(self, real_img, epochs=50):
        """Train GAN on single image"""
        optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        criterion = nn.BCELoss()
        
        # Prepare real image
        real_img = real_img.to(self.device)
        
        for epoch in range(epochs):
            # Train Discriminator
            optimizer_D.zero_grad()
            
            # Real images (with slight augmentation from single image)
            real_aug = self._augment_training_image(real_img)
            real_label = torch.ones(1, 1).to(self.device)
            fake_label = torch.zeros(1, 1).to(self.device)
            
            real_output = self.discriminator(real_aug)
            d_real_loss = criterion(real_output, real_label)
            
            # Fake images
            z = torch.randn(1, self.latent_dim).to(self.device)
            fake_img = self.generator(z)
            fake_output = self.discriminator(fake_img.detach())
            d_fake_loss = criterion(fake_output, fake_label)
            
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            optimizer_D.step()
            
            # Train Generator
            optimizer_G.zero_grad()
            z = torch.randn(1, self.latent_dim).to(self.device)
            fake_img = self.generator(z)
            fake_output = self.discriminator(fake_img)
            g_loss = criterion(fake_output, real_label)
            
            g_loss.backward()
            optimizer_G.step()
            
            # Print progress every 25 epochs
            if (epoch + 1) % 25 == 0:
                print(f"   Epoch [{epoch+1}/{epochs}] D_loss: {d_loss.item():.4f}, G_loss: {g_loss.item():.4f}")
    
    def _preprocess_image(self, img):
        """Preprocess image for model input"""
        # Resize to target size
        if img.shape[:2] != (self.image_size, self.image_size):
            img = cv2.resize(img, (self.image_size, self.image_size))
        
        # Normalize to [-1, 1]
        img = img.astype(np.float32) / 127.5 - 1.0
        img = torch.tensor(img).permute(2, 0, 1).flatten().unsqueeze(0)
        
        return img
    
    def _augment_training_image(self, img):
        """Augment single image for GAN training"""
        img = img.view(self.image_size, self.image_size, 3)
        
        # Random transformations
        if random.random() > 0.5:
            img = torch.flip(img, dims=[0])
        
        # Brightness variation
        brightness = 0.8 + 0.4 * random.random()
        img = img * brightness
        
        # Small noise
        noise = torch.randn_like(img) * 0.02
        img = img + noise
        
        # Clip to valid range
        img = torch.clamp(img, -1, 1)
        return img.flatten().unsqueeze(0)
    
    def _apply_variations(self, img):
        """Apply controlled variations to generated image"""
        # Ensure correct range
        img = np.clip(img, -1, 1)
        img = ((img + 1) / 2 * 255).astype(np.uint8)
        
        # Scale variation
        scale = random.uniform(0.85, 1.15)
        h, w = img.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h))
        img = cv2.resize(img, (self.image_size, self.image_size))
        
        # Lighting variation
        brightness = random.uniform(0.7, 1.3)
        img = img.astype(np.float32) * brightness
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        # Pose offset (small translation)
        dx = random.randint(-8, 8)
        dy = random.randint(-8, 8)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, M, (self.image_size, self.image_size), borderMode=cv2.BORDER_REFLECT)
        
        return img