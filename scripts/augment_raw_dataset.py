#!/usr/bin/env python3
"""
Raw Dataset Augmentation Script

This script augments the raw dataset to reach 650 samples per ethnic group
using various augmentation techniques while maintaining data quality.

Usage:
    python scripts/augment_raw_dataset.py --input-dir dataset/raw --output-dir dataset/raw_augmented --target-count 650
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
import albumentations as A

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.utils import TrainingLogger, ProgressTracker


class DatasetAugmenter:
    """Comprehensive dataset augmentation for ethnic classification."""
    
    def __init__(self, logger: TrainingLogger, progress: ProgressTracker):
        self.logger = logger
        self.progress = progress
        
        # Define augmentation pipelines for different scenarios
        self.augmentation_pipelines = {
            'light': A.Compose([
                A.HorizontalFlip(p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
                A.RandomGamma(gamma_limit=(90, 110), p=0.3),
                A.GaussNoise(var_limit=(10, 30), p=0.2),
            ]),
            
            'medium': A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
                A.RandomGamma(gamma_limit=(85, 115), p=0.4),
                A.GaussNoise(var_limit=(10, 40), p=0.3),
                A.Blur(blur_limit=3, p=0.2),
                A.RandomRotate90(p=0.1),
            ]),
            
            'heavy': A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.4),
                A.Blur(blur_limit=5, p=0.3),
                A.RandomRotate90(p=0.2),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.3),
                A.Perspective(scale=(0.05, 0.1), p=0.2),
            ]),
            
            'extreme': A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.8),
                A.RandomGamma(gamma_limit=(75, 125), p=0.6),
                A.GaussNoise(var_limit=(10, 60), p=0.5),
                A.Blur(blur_limit=7, p=0.4),
                A.RandomRotate90(p=0.3),
                A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=20, p=0.4),
                A.Perspective(scale=(0.05, 0.15), p=0.3),
                A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=0.2),
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, alpha_coef=0.1, p=0.2),
            ])
        }
        
        # Quality preservation settings
        self.quality_thresholds = {
            'min_size': (100, 100),  # Minimum image dimensions
            'max_size': (2000, 2000),  # Maximum image dimensions
            'min_contrast': 0.1,  # Minimum contrast ratio
            'max_noise': 0.3,  # Maximum noise level
        }
    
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
            # Validate image quality
            if not self._validate_image_quality(image):
                return False
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save with high quality
            success = cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return success
        except Exception as e:
            self.logger.error(f"Failed to save image {output_path}: {str(e)}")
            return False
    
    def _validate_image_quality(self, image: np.ndarray) -> bool:
        """Validate image quality before saving."""
        if image is None or image.size == 0:
            return False
        
        h, w = image.shape[:2]
        
        # Check dimensions
        if h < self.quality_thresholds['min_size'][0] or w < self.quality_thresholds['min_size'][1]:
            return False
        if h > self.quality_thresholds['max_size'][0] or w > self.quality_thresholds['max_size'][1]:
            return False
        
        # Check contrast
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = gray.std()
        if contrast < self.quality_thresholds['min_contrast'] * 255:
            return False
        
        return True
    
    def augment_image(self, image: np.ndarray, pipeline_name: str, num_augmentations: int = 1) -> List[np.ndarray]:
        """Apply augmentation pipeline to image."""
        if image is None:
            return []
        
        pipeline = self.augmentation_pipelines[pipeline_name]
        augmented_images = []
        
        for _ in range(num_augmentations):
            try:
                augmented = pipeline(image=image)['image']
                if self._validate_image_quality(augmented):
                    augmented_images.append(augmented)
            except Exception as e:
                self.logger.warning(f"Augmentation failed: {str(e)}")
                continue
        
        return augmented_images
    
    def calculate_augmentation_strategy(self, current_count: int, target_count: int) -> Dict[str, int]:
        """Calculate optimal augmentation strategy for each ethnic group."""
        needed = target_count - current_count
        
        if needed <= 0:
            return {'original': current_count, 'light': 0, 'medium': 0, 'heavy': 0, 'extreme': 0}
        
        # Strategy based on current count
        if current_count < 50:  # Very small dataset
            return {
                'original': current_count,
                'light': min(needed // 2, current_count * 3),
                'medium': min(needed // 3, current_count * 2),
                'heavy': min(needed // 4, current_count * 2),
                'extreme': max(0, needed - (needed // 2 + needed // 3 + needed // 4))
            }
        elif current_count < 100:  # Small dataset
            return {
                'original': current_count,
                'light': min(needed // 2, current_count * 2),
                'medium': min(needed // 3, current_count * 1),
                'heavy': min(needed // 4, current_count * 1),
                'extreme': max(0, needed - (needed // 2 + needed // 3 + needed // 4))
            }
        else:  # Medium dataset
            return {
                'original': current_count,
                'light': min(needed // 2, current_count * 1),
                'medium': min(needed // 3, current_count * 1),
                'heavy': min(needed // 4, current_count * 1),
                'extreme': max(0, needed - (needed // 2 + needed // 3 + needed // 4))
            }
    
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
        self.logger.info(f"Processing {ethnic_name}: {current_count} original images")
        
        # Calculate augmentation strategy
        strategy = self.calculate_augmentation_strategy(current_count, target_count)
        self.logger.info(f"Augmentation strategy for {ethnic_name}: {strategy}")
        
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
        
        # Apply augmentations
        augmentation_counts = {'light': 0, 'medium': 0, 'heavy': 0, 'extreme': 0}
        
        for pipeline_name, target_augmentations in strategy.items():
            if pipeline_name == 'original' or target_augmentations <= 0:
                continue
            
            self.logger.info(f"Applying {pipeline_name} augmentation for {ethnic_name}")
            
            # Calculate augmentations per original image
            augs_per_image = max(1, target_augmentations // current_count)
            
            for i, image_path in enumerate(image_files):
                if augmentation_counts[pipeline_name] >= target_augmentations:
                    break
                
                image = self.load_image(str(image_path))
                if image is None:
                    continue
                
                # Generate augmentations
                augmented_images = self.augment_image(image, pipeline_name, augs_per_image)
                
                for j, aug_image in enumerate(augmented_images):
                    if augmentation_counts[pipeline_name] >= target_augmentations:
                        break
                    
                    output_path = os.path.join(ethnic_output_dir, 
                                             f"{pipeline_name}_{i:03d}_{j:02d}_{image_path.name}")
                    if self.save_image(aug_image, output_path):
                        augmentation_counts[pipeline_name] += 1
        
        # Final statistics
        total_generated = original_count + sum(augmentation_counts.values())
        self.logger.info(f"{ethnic_name} completed: {total_generated} total images")
        self.logger.info(f"  Original: {original_count}")
        for aug_type, count in augmentation_counts.items():
            self.logger.info(f"  {aug_type}: {count}")
        
        return {
            'original': original_count,
            'total': total_generated,
            **augmentation_counts
        }


def main():
    parser = argparse.ArgumentParser(description='Augment raw dataset to target count per ethnic group')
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
    
    # Setup logging
    import logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = TrainingLogger('dataset_augmenter', console_level=log_level)
    progress = ProgressTracker(logger)
    
    try:
        # Create augmenter
        augmenter = DatasetAugmenter(logger, progress)
        
        # Process each ethnic group
        total_stats = {}
        for ethnic in args.ethnic_groups:
            logger.info(f"Processing ethnic group: {ethnic}")
            stats = augmenter.process_ethnic_group(
                args.input_dir, args.output_dir, ethnic, args.target_count
            )
            total_stats[ethnic] = stats
        
        # Print final summary
        logger.info("=== Final Augmentation Summary ===")
        for ethnic, stats in total_stats.items():
            logger.info(f"{ethnic}: {stats.get('total', 0)} images")
        
        logger.info(f"Augmentation completed! Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Augmentation failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
