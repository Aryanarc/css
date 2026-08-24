import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import random
from tqdm import tqdm

class SingleImageGAN(nn.Module):
    """Simplified GAN for single image generation"""
    def __init__(self, latent_dim=100):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Generator
        self.generator = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Linear(1024, 64*64*3),
            nn.Tanh()
        )
        
        # Discriminator
        self.discriminator = nn.Sequential(
            nn.Linear(64*64*3, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def generate(self, img, num_samples=500):
        """Generate synthetic variations from single image"""
        # Convert image to tensor
        if isinstance(img, np.ndarray):
            img_tensor = torch.tensor(img, dtype=torch.float32)
        else:
            img_tensor = img
        
        # Train GAN on this single image
        self.train_gan(img_tensor, epochs=200)
        
        # Generate variations
        variations = []
        with torch.no_grad():
            for _ in tqdm(range(num_samples), desc="Generating variations"):
                # Sample random latent vector
                z = torch.randn(1, self.latent_dim)
                
                # Generate different variations by manipulating latent space
                # Add style variations
                style_scale = 0.5 + random.random() * 1.0
                style_shift = (random.random() - 0.5) * 0.2
                
                z = z * style_scale + style_shift
                
                # Generate image
                gen_img = self.generator(z)
                gen_img = gen_img.view(64, 64, 3)
                
                # Add controlled variations
                gen_img = self.apply_controlled_variations(gen_img)
                
                variations.append(gen_img.numpy())
        
        return variations
    
    def train_gan(self, real_img, epochs=200):
        """Train GAN on single image"""
        optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=0.0002)
        optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=0.0002)
        criterion = nn.BCELoss()
        
        real_img = real_img.view(-1, 64*64*3)
        
        for epoch in range(epochs):
            # Train Discriminator
            optimizer_D.zero_grad()
            
            # Real images (slightly augmented from the single image)
            real_aug = self.augment_single_image(real_img)
            real_label = torch.ones(1, 1)
            fake_label = torch.zeros(1, 1)
            
            real_output = self.discriminator(real_aug)
            d_real_loss = criterion(real_output, real_label)
            
            # Fake images
            z = torch.randn(1, self.latent_dim)
            fake_img = self.generator(z)
            fake_output = self.discriminator(fake_img.detach())
            d_fake_loss = criterion(fake_output, fake_label)
            
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            optimizer_D.step()
            
            # Train Generator
            optimizer_G.zero_grad()
            z = torch.randn(1, self.latent_dim)
            fake_img = self.generator(z)
            fake_output = self.discriminator(fake_img)
            g_loss = criterion(fake_output, real_label)
            
            g_loss.backward()
            optimizer_G.step()
    
    def augment_single_image(self, img):
        """Augment the single image for training"""
        img = img.view(64, 64, 3)
        # Add small variations
        if random.random() > 0.5:
            img = torch.flip(img, dims=[0])  # horizontal flip
        img = img * (0.8 + 0.4 * random.random())  # brightness
        img = img + torch.randn_like(img) * 0.02  # slight noise
        return img.view(-1, 64*64*3)
    
    def apply_controlled_variations(self, img):
        """Apply controlled variations to generated image"""
        img = img.numpy()
        
        # Scale variation
        scale = random.uniform(0.8, 1.2)
        h, w = img.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h))
        img = cv2.resize(img, (64, 64))
        
        # Lighting variation
        brightness = random.uniform(0.6, 1.4)
        img = img * brightness
        
        # Pose offset (small translation)
        dx = random.randint(-5, 5)
        dy = random.randint(-5, 5)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, M, (64, 64))
        
        return img