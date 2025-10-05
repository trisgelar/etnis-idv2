#!/usr/bin/env python3
"""
Simple Dataset Augmentation Script

A lightweight augmentation script using only OpenCV and PIL for basic transformations.
Use this if you prefer not to install albumentations.

Usage:
    python scripts/simple_augment_dataset.py --input-dir dataset/raw --output-dir dataset/raw_augmented --target-count 650
"""

import os
import cv2
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Dict
import random
from PIL import Image, ImageEnhance, ImageFilter

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.utils import TrainingLogger, ProgressTracker


class SimpleAugmenter:
    """Simple augmentation using OpenCV and PIL."""
    
    def __init__(self, logger: TrainingLogger, progress: ProgressTracker):
        self.logger = logger
        self.progress = progress
        self.augmentation_count = 0
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image with error handling."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                # Try with PIL as fallback
                pil_image = Image.open(image_path)
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            return image
        except Exception as e:
            self.logger.error(f"Failed to load image {image_path}: {str(e)}")
            return None
    
    def save_image(self, image: np.ndarray, output_path: str) -> bool:
        """Save image with quality validation."""
        try:
            if image is None or image.size == 0:
                return False
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save with high quality
            success = cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return success
        except Exception as e:
            self.logger.error(f"Failed to save image {output_path}: {str(e)}")
            return False
    
    def horizontal_flip(self, image: np.ndarray) -> np.ndarray:
        """Horizontal flip augmentation."""
        return cv2.flip(image, 1)
    
    def brightness_contrast(self, image: np.ndarray, brightness: float = 0.0, contrast: float = 1.0) -> np.ndarray:
        """Adjust brightness and contrast."""
        return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    
    def rotation(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by angle degrees."""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h))
    
    def gaussian_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply Gaussian blur."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def gaussian_noise(self, image: np.ndarray, noise_factor: float = 0.1) -> np.ndarray:
        """Add Gaussian noise."""
        noise = np.random.normal(0, noise_factor * 255, image.shape).astype(np.uint8)
        noisy_image = cv2.add(image, noise)
        return np.clip(noisy_image, 0, 255)
    
    def color_jitter(self, image: np.ndarray, brightness: float = 0.1, contrast: float = 0.1, 
                    saturation: float = 0.1) -> np.ndarray:
        """Apply color jittering using PIL."""
        try:
            # Convert to PIL
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Apply enhancements
            if brightness != 0:
                enhancer = ImageEnhance.Brightness(pil_image)
                pil_image = enhancer.enhance(1 + brightness)
            
            if contrast != 0:
                enhancer = ImageEnhance.Contrast(pil_image)
                pil_image = enhancer.enhance(1 + contrast)
            
            if saturation != 0:
                enhancer = ImageEnhance.Color(pil_image)
                pil_image = enhancer.enhance(1 + saturation)
            
            # Convert back to OpenCV
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            self.logger.warning(f"Color jitter failed: {str(e)}")
            return image
    
    def perspective_transform(self, image: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Apply perspective transformation."""
        h, w = image.shape[:2]
        
        # Define source points
        src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        
        # Define destination points with perspective
        offset = int(min(w, h) * strength)
        dst_points = np.float32([
            [offset, offset],
            [w - offset, offset],
            [w - offset, h - offset],
            [offset, h - offset]
        ])
        
        # Get perspective matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        # Apply transformation
        return cv2.warpPerspective(image, matrix, (w, h))
    
    def generate_augmentations(self, image: np.ndarray, num_augmentations: int) -> List[np.ndarray]:
        """Generate multiple augmented versions of an image."""
        augmentations = []
        
        for i in range(num_augmentations):
            aug_image = image.copy()
            
            # Randomly apply transformations
            if random.random() < 0.5:  # 50% chance
                aug_image = self.horizontal_flip(aug_image)
            
            if random.random() < 0.4:  # 40% chance
                brightness = random.uniform(-30, 30)
                contrast = random.uniform(0.8, 1.2)
                aug_image = self.brightness_contrast(aug_image, brightness, contrast)
            
            if random.random() < 0.3:  # 30% chance
                angle = random.uniform(-15, 15)
                aug_image = self.rotation(aug_image, angle)
            
            if random.random() < 0.2:  # 20% chance
                kernel_size = random.choice([3, 5, 7])
                aug_image = self.gaussian_blur(aug_image, kernel_size)
            
            if random.random() < 0.3:  # 30% chance
                noise_factor = random.uniform(0.05, 0.15)
                aug_image = self.gaussian_noise(aug_image, noise_factor)
            
            if random.random() < 0.3:  # 30% chance
                brightness = random.uniform(-0.1, 0.1)
                contrast = random.uniform(-0.1, 0.1)
                saturation = random.uniform(-0.1, 0.1)
                aug_image = self.color_jitter(aug_image, brightness, contrast, saturation)
            
            if random.random() < 0.1:  # 10% chance
                strength = random.uniform(0.05, 0.15)
                aug_image = self.perspective_transform(aug_image, strength)
            
            augmentations.append(aug_image)
        
        return augmentations
    
    def process_ethnic_group(self, input_dir: str, output_dir: str, ethnic_name: str, 
                           target_count: int) -> Dict[str, int]:
        """Process a single ethnic group with augmentation."""
        ethnic_input_dir = os.path.join(input_dir, ethnic_name)
        ethnic_output_dir = os.path.join(output_dir, ethnic_name)
        
        if not os.path.exists(ethnic_input_dir):
            self.logger.warning(f"Input directory not found: {ethnic_input_dir}")
            return {}
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(ethnic_input_dir).glob(ext))
        
        current_count = len(image_files)
        needed_count = target_count - current_count
        
        print(f"\nProcessing {ethnic_name}: {current_count} original images, need {needed_count} more")
        self.logger.info(f"Processing {ethnic_name}: {current_count} original images, need {needed_count} more")
        
        if needed_count <= 0:
            self.logger.info(f"{ethnic_name} already has enough images")
            return {'original': current_count, 'augmented': 0, 'total': current_count}
        
        # Create output directory
        os.makedirs(ethnic_output_dir, exist_ok=True)
        
        # Copy original images
        original_count = 0
        for i, image_path in enumerate(image_files):
            image = self.load_image(str(image_path))
            if image is not None:
                output_path = os.path.join(ethnic_output_dir, f"original_{i:03d}_{image_path.name}")
                if self.save_image(image, output_path):
                    original_count += 1
        
        # Calculate augmentations needed per image
        augs_per_image = max(1, needed_count // current_count)
        remaining_needed = needed_count
        
        print(f"Generating {augs_per_image} augmentations per image for {ethnic_name}")
        self.logger.info(f"Generating {augs_per_image} augmentations per image for {ethnic_name}")
        
        # Generate augmentations
        augmented_count = 0
        for i, image_path in enumerate(image_files):
            if remaining_needed <= 0:
                break
            
            image = self.load_image(str(image_path))
            if image is None:
                continue
            
            # Generate augmentations for this image
            current_augs = min(augs_per_image, remaining_needed)
            augmented_images = self.generate_augmentations(image, current_augs)
            
            for j, aug_image in enumerate(augmented_images):
                if remaining_needed <= 0:
                    break
                
                output_path = os.path.join(ethnic_output_dir, 
                                         f"aug_{i:03d}_{j:02d}_{image_path.name}")
                if self.save_image(aug_image, output_path):
                    augmented_count += 1
                    remaining_needed -= 1
        
        total_count = original_count + augmented_count
        print(f"{ethnic_name} completed: {total_count} total images")
        print(f"  Original: {original_count}")
        print(f"  Augmented: {augmented_count}")
        
        self.logger.info(f"{ethnic_name} completed: {total_count} total images")
        self.logger.info(f"  Original: {original_count}")
        self.logger.info(f"  Augmented: {augmented_count}")
        
        return {
            'original': original_count,
            'augmented': augmented_count,
            'total': total_count
        }


def main():
    print("Starting augmentation script...")
    
    parser = argparse.ArgumentParser(description='Simple dataset augmentation')
    parser.add_argument('--input-dir', default='dataset/raw',
                       help='Input directory containing ethnic subdirectories')
    parser.add_argument('--output-dir', default='dataset/raw_augmented',
                       help='Output directory for augmented dataset')
    parser.add_argument('--target-count', type=int, default=650,
                       help='Target number of images per ethnic group')
    parser.add_argument('--ethnic-groups', nargs='+', 
                       default=['ambon', 'bali', 'batak', 'papua'],
                       help='Ethnic groups to process')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    print(f"Arguments parsed: {args}")
    
    # Setup logging
    import logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = TrainingLogger('simple_augmenter', console_level=log_level)
    progress = ProgressTracker(logger)
    
    # Add console output
    print("=" * 60)
    print("SIMPLE DATASET AUGMENTATION")
    print("=" * 60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target count per ethnic group: {args.target_count}")
    print(f"Ethnic groups: {', '.join(args.ethnic_groups)}")
    print("=" * 60)
    
    try:
        # Create augmenter
        augmenter = SimpleAugmenter(logger, progress)
        
        # Process each ethnic group
        total_stats = {}
        for ethnic in args.ethnic_groups:
            logger.info(f"Processing ethnic group: {ethnic}")
            stats = augmenter.process_ethnic_group(
                args.input_dir, args.output_dir, ethnic, args.target_count
            )
            total_stats[ethnic] = stats
        
        # Print final summary
        print("\n" + "=" * 60)
        print("FINAL AUGMENTATION SUMMARY")
        print("=" * 60)
        for ethnic, stats in total_stats.items():
            print(f"{ethnic}: {stats.get('total', 0)} images")
        print("=" * 60)
        print(f"Augmentation completed! Results saved to: {args.output_dir}")
        print("=" * 60)
        
        logger.info("=== Final Augmentation Summary ===")
        for ethnic, stats in total_stats.items():
            logger.info(f"{ethnic}: {stats.get('total', 0)} images")
        
        logger.info(f"Augmentation completed! Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Augmentation failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
