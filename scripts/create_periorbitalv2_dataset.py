#!/usr/bin/env python3
"""
Create Periorbital v2 Dataset

This script creates a new dataset_periorbitalv2 by combining:
1. Existing dataset_periorbital (Banjar, Bugis, Javanese, Malay, Sundanese)
2. New ethnic groups from dataset_holistik (Bali, Batak, Papua, Ambon)

Usage:
    python scripts/create_periorbitalv2_dataset.py
"""

import os
import shutil
import argparse
import logging
from pathlib import Path

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.utils import TrainingLogger, ProgressTracker
from scripts.crop_periorbital_regions import PeriorbitalCropper


def copy_existing_periorbital_data(source_dir: str, target_dir: str, logger: TrainingLogger) -> None:
    """Copy existing periorbital data to the new v2 dataset."""
    if not os.path.exists(source_dir):
        logger.warning(f"Source periorbital directory not found: {source_dir}")
        return
    
    logger.info(f"Copying existing periorbital data from {source_dir} to {target_dir}")
    
    # Copy all ethnic groups from existing periorbital dataset
    for ethnic in os.listdir(source_dir):
        source_ethnic_dir = os.path.join(source_dir, ethnic)
        if os.path.isdir(source_ethnic_dir):
            target_ethnic_dir = os.path.join(target_dir, ethnic)
            if os.path.exists(target_ethnic_dir):
                logger.info(f"Ethnic group {ethnic} already exists in target, skipping copy")
                continue
            
            logger.info(f"Copying {ethnic} data...")
            shutil.copytree(source_ethnic_dir, target_ethnic_dir)
            
            # Count images
            image_count = len([f for f in os.listdir(target_ethnic_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            logger.info(f"Copied {image_count} images for {ethnic}")


def process_new_ethnic_groups(source_dir: str, target_dir: str, 
                            new_ethnic_groups: list, logger: TrainingLogger, 
                            progress: ProgressTracker) -> None:
    """Process new ethnic groups from holistic dataset."""
    if not os.path.exists(source_dir):
        logger.warning(f"Source holistic directory not found: {source_dir}")
        return
    
    logger.info(f"Processing new ethnic groups: {new_ethnic_groups}")
    
    # Create cropper
    cropper = PeriorbitalCropper(logger, progress)
    
    # Process each new ethnic group
    for ethnic in new_ethnic_groups:
        source_ethnic_dir = os.path.join(source_dir, ethnic)
        if not os.path.exists(source_ethnic_dir):
            logger.warning(f"Ethnic group directory not found: {source_ethnic_dir}")
            continue
        
        logger.info(f"Processing {ethnic} from holistic dataset...")
        
        # Count images for progress tracking
        image_files = [f for f in os.listdir(source_ethnic_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not image_files:
            logger.warning(f"No images found for {ethnic}")
            continue
        
        # Create target directory
        target_ethnic_dir = os.path.join(target_dir, ethnic)
        os.makedirs(target_ethnic_dir, exist_ok=True)
        
        # Process images
        progress.start(f"Processing {ethnic} ({len(image_files)} images)")
        
        processed = 0
        for img_name in image_files:
            img_path = os.path.join(source_ethnic_dir, img_name)
            save_path = os.path.join(target_ethnic_dir, img_name)
            
            success = cropper.process_image(img_path, save_path)
            processed += 1
            progress.update(processed, len(image_files))
        
        progress.complete(f"Processing {ethnic}")
        
        # Count successful crops
        successful_crops = len([f for f in os.listdir(target_ethnic_dir) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        logger.info(f"Successfully processed {successful_crops}/{len(image_files)} images for {ethnic}")


def create_dataset_summary(dataset_dir: str, logger: TrainingLogger) -> None:
    """Create a summary of the dataset."""
    if not os.path.exists(dataset_dir):
        logger.warning(f"Dataset directory not found: {dataset_dir}")
        return
    
    logger.info("=== Dataset Summary ===")
    
    total_images = 0
    ethnic_groups = []
    
    for ethnic in sorted(os.listdir(dataset_dir)):
        ethnic_dir = os.path.join(dataset_dir, ethnic)
        if os.path.isdir(ethnic_dir):
            image_count = len([f for f in os.listdir(ethnic_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            ethnic_groups.append((ethnic, image_count))
            total_images += image_count
            logger.info(f"{ethnic}: {image_count} images")
    
    logger.info(f"Total ethnic groups: {len(ethnic_groups)}")
    logger.info(f"Total images: {total_images}")
    
    # Save summary to file
    summary_file = os.path.join(dataset_dir, "dataset_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("Periorbital v2 Dataset Summary\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total ethnic groups: {len(ethnic_groups)}\n")
        f.write(f"Total images: {total_images}\n\n")
        f.write("Ethnic groups:\n")
        for ethnic, count in ethnic_groups:
            f.write(f"  {ethnic}: {count} images\n")
    
    logger.info(f"Dataset summary saved to: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='Create periorbital v2 dataset')
    parser.add_argument('--existing-periorbital', default='dataset/dataset_periorbital',
                       help='Path to existing periorbital dataset (default: dataset/dataset_periorbital)')
    parser.add_argument('--holistic-source', default='dataset/dataset_holistik',
                       help='Path to holistic dataset source (default: dataset/dataset_holistik)')
    parser.add_argument('--output-dir', default='dataset_periorbitalv2',
                       help='Output directory for periorbital v2 dataset (default: dataset_periorbitalv2)')
    parser.add_argument('--new-ethnic-groups', nargs='+', 
                       default=['Bali', 'Batak', 'Papua', 'Ambon'],
                       help='New ethnic groups to add (default: Bali Batak Papua Ambon)')
    parser.add_argument('--skip-existing', action='store_true',
                       help='Skip copying existing periorbital data if target exists')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = TrainingLogger('create_periorbitalv2', log_level=args.log_level)
    progress = ProgressTracker(logger)
    
    try:
        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)
        logger.info(f"Creating periorbital v2 dataset in: {args.output_dir}")
        
        # Step 1: Copy existing periorbital data
        if not args.skip_existing:
            copy_existing_periorbital_data(args.existing_periorbital, args.output_dir, logger)
        else:
            logger.info("Skipping existing periorbital data copy")
        
        # Step 2: Process new ethnic groups
        process_new_ethnic_groups(args.holistic_source, args.output_dir, 
                                args.new_ethnic_groups, logger, progress)
        
        # Step 3: Create dataset summary
        create_dataset_summary(args.output_dir, logger)
        
        logger.info("Periorbital v2 dataset creation completed successfully!")
        
    except Exception as e:
        logger.error(f"Dataset creation failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
