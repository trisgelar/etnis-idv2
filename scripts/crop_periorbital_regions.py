#!/usr/bin/env python3
"""
Periorbital Region Cropping Script

This script crops the periorbital (eye) regions from face images using MediaPipe
face mesh landmarks. It processes both existing dataset_periorbital and new
ethnic groups (Bali, Batak, Papua, Ambon) to create dataset_periorbitalv2.

Usage:
    python scripts/crop_periorbital_regions.py --input-dir dataset/dataset_holistik --output-dir dataset_periorbitalv2
    python scripts/crop_periorbital_regions.py --input-dir dataset/dataset_periorbital --output-dir dataset_periorbitalv2 --append
"""

import cv2
import mediapipe as mp
import os
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.utils import TrainingLogger, ProgressTracker


class PeriorbitalCropper:
    """Crops periorbital regions from face images using MediaPipe face mesh."""
    
    def __init__(self, logger: Optional[TrainingLogger] = None, progress: Optional[ProgressTracker] = None):
        self.logger = logger or TrainingLogger('periorbital_cropper')
        self.progress = progress or ProgressTracker(self.logger)
        
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True, 
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Periorbital landmark indices (MediaPipe face mesh)
        # Left eye: 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
        # Right eye: 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
        # Additional points for better coverage: 1 (nose tip), 10 (chin)
        self.periorbital_landmarks = [
            33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,  # Left eye
            362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,  # Right eye
            1, 10  # Nose and chin for context
        ]
        
        self.stats = {
            'total_processed': 0,
            'successful_crops': 0,
            'failed_detections': 0,
            'failed_crops': 0
        }
    
    def crop_periorbital_region(self, image: np.ndarray, padding: int = 40) -> Optional[np.ndarray]:
        """
        Crop periorbital region from a face image.
        
        Args:
            image: Input BGR image
            padding: Padding around the detected region
            
        Returns:
            Cropped periorbital region or None if detection fails
        """
        h, w, _ = image.shape
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if not results.multi_face_landmarks:
            return None
            
        landmarks = results.multi_face_landmarks[0].landmark
        
        # Extract coordinates for periorbital landmarks
        x_coords = []
        y_coords = []
        
        for landmark_idx in self.periorbital_landmarks:
            if landmark_idx < len(landmarks):
                x_coords.append(int(landmarks[landmark_idx].x * w))
                y_coords.append(int(landmarks[landmark_idx].y * h))
        
        if not x_coords or not y_coords:
            return None
        
        # Calculate bounding box with padding
        x_min = max(0, min(x_coords) - padding)
        x_max = min(w, max(x_coords) + padding)
        y_min = max(0, min(y_coords) - padding)
        y_max = min(h, max(y_coords) + padding)
        
        # Ensure valid dimensions
        if x_max <= x_min or y_max <= y_min:
            return None
            
        crop = image[y_min:y_max, x_min:x_max]
        
        # Validate crop size
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None
            
        return crop
    
    def process_image(self, input_path: str, output_path: str, padding: int = 40) -> bool:
        """
        Process a single image and save the cropped periorbital region.
        
        Args:
            input_path: Path to input image
            output_path: Path to save cropped image
            padding: Padding around the detected region
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load image
            image = cv2.imread(input_path)
            if image is None:
                self.logger.warning(f"Could not load image: {input_path}")
                self.stats['failed_crops'] += 1
                return False
            
            # Crop periorbital region
            cropped = self.crop_periorbital_region(image, padding)
            if cropped is None:
                self.logger.warning(f"Face detection failed for: {input_path}")
                self.stats['failed_detections'] += 1
                return False
            
            # Save cropped image
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            success = cv2.imwrite(output_path, cropped)
            
            if success:
                self.stats['successful_crops'] += 1
                return True
            else:
                self.logger.error(f"Failed to save cropped image: {output_path}")
                self.stats['failed_crops'] += 1
                return False
                
        except Exception as e:
            self.logger.error(f"Error processing {input_path}: {str(e)}")
            self.stats['failed_crops'] += 1
            return False
    
    def process_directory(self, input_dir: str, output_dir: str, 
                         ethnic_groups: Optional[List[str]] = None,
                         padding: int = 40, append_mode: bool = False) -> None:
        """
        Process all images in a directory structure.
        
        Args:
            input_dir: Input directory containing ethnic subdirectories
            output_dir: Output directory for cropped images
            ethnic_groups: List of ethnic groups to process (None for all)
            padding: Padding around detected regions
            append_mode: If True, append to existing output directory
        """
        self.logger.info(f"Starting periorbital cropping from {input_dir} to {output_dir}")
        
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        # Get list of ethnic groups to process
        if ethnic_groups is None:
            ethnic_groups = [d for d in os.listdir(input_dir) 
                           if os.path.isdir(os.path.join(input_dir, d))]
        
        self.logger.info(f"Processing ethnic groups: {ethnic_groups}")
        
        # Count total images for progress tracking
        total_images = 0
        for ethnic in ethnic_groups:
            ethnic_folder = os.path.join(input_dir, ethnic)
            if os.path.exists(ethnic_folder):
                total_images += len([f for f in os.listdir(ethnic_folder) 
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        
        self.progress.start_task(f"Periorbital Cropping ({total_images} images)", total_images)
        
        processed = 0
        for ethnic in ethnic_groups:
            ethnic_folder = os.path.join(input_dir, ethnic)
            if not os.path.exists(ethnic_folder):
                self.logger.warning(f"Ethnic folder not found: {ethnic_folder}")
                continue
            
            # Create output folder
            save_folder = os.path.join(output_dir, ethnic)
            if not append_mode:
                os.makedirs(save_folder, exist_ok=True)
            else:
                os.makedirs(save_folder, exist_ok=True)
            
            # Process images in ethnic folder
            image_files = [f for f in os.listdir(ethnic_folder) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            self.logger.info(f"Processing {len(image_files)} images for {ethnic}")
            
            for img_name in image_files:
                img_path = os.path.join(ethnic_folder, img_name)
                save_path = os.path.join(save_folder, img_name)
                
                # Skip if file already exists in append mode
                if append_mode and os.path.exists(save_path):
                    processed += 1
                    self.progress.update_progress(processed)
                    continue
                
                success = self.process_image(img_path, save_path, padding)
                self.stats['total_processed'] += 1
                processed += 1
                self.progress.update_progress(processed)
        
        self.progress.complete_task()
        self._print_statistics()
    
    def _print_statistics(self) -> None:
        """Print processing statistics."""
        self.logger.info("=== Processing Statistics ===")
        self.logger.info(f"Total processed: {self.stats['total_processed']}")
        self.logger.info(f"Successful crops: {self.stats['successful_crops']}")
        self.logger.info(f"Failed detections: {self.stats['failed_detections']}")
        self.logger.info(f"Failed crops: {self.stats['failed_crops']}")
        
        if self.stats['total_processed'] > 0:
            success_rate = (self.stats['successful_crops'] / self.stats['total_processed']) * 100
            self.logger.info(f"Success rate: {success_rate:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Crop periorbital regions from face images')
    parser.add_argument('--input-dir', required=True,
                       help='Input directory containing ethnic subdirectories')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory for cropped periorbital images')
    parser.add_argument('--ethnic-groups', nargs='+',
                       help='Specific ethnic groups to process (default: all)')
    parser.add_argument('--padding', type=int, default=40,
                       help='Padding around detected periorbital region (default: 40)')
    parser.add_argument('--append', action='store_true',
                       help='Append to existing output directory (skip existing files)')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Setup logging
    import logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = TrainingLogger('periorbital_cropper', console_level=log_level)
    progress = ProgressTracker(logger)
    
    # Add console output
    print("=" * 60)
    print("PERIORBITAL REGION CROPPING")
    print("=" * 60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    if args.ethnic_groups:
        print(f"Ethnic groups: {', '.join(args.ethnic_groups)}")
    else:
        print("Ethnic groups: All found in input directory")
    print(f"Padding: {args.padding} pixels")
    print(f"Append mode: {args.append}")
    print("=" * 60)
    
    try:
        print("Creating cropper...")
        # Create cropper and process
        cropper = PeriorbitalCropper(logger, progress)
        print("Starting directory processing...")
        cropper.process_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            ethnic_groups=args.ethnic_groups,
            padding=args.padding,
            append_mode=args.append
        )
        
        print("Processing completed successfully!")
        print(f"Results saved to: {args.output_dir}")
        logger.info(f"Periorbital cropping completed successfully!")
        logger.info(f"Results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"ERROR: {str(e)}")
        logger.error(f"Periorbital cropping failed: {str(e)}")
        raise


if __name__ == '__main__':
    print("Script starting...")
    main()
    print("Script completed!")
