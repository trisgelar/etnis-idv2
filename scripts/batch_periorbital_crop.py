#!/usr/bin/env python3
"""
Batch Periorbital Region Cropping Script

Processes images in smaller batches with progress saving and resume capability.
"""

import cv2
import mediapipe as mp
import os
import argparse
from pathlib import Path
import numpy as np
import logging
import json
import time

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class BatchPeriorbitalCropper:
    """Batch periorbital region cropper with resume capability."""
    
    def __init__(self, padding=20, batch_size=50):
        self.padding = padding
        self.batch_size = batch_size
        
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Periorbital landmark indices
        self.periorbital_indices = [
            33, 133, 160, 159, 158, 144, 145, 153, 154, 155,
            362, 263, 387, 386, 385, 373, 374, 380, 381, 382,
            1, 10, 151, 152, 156, 157, 161, 162, 163, 164, 165
        ]
        
        # Statistics
        self.stats = {
            'total_processed': 0,
            'faces_detected': 0,
            'successful_crops': 0,
            'failed': 0,
            'processed_files': []
        }
    
    def save_progress(self, output_dir, ethnic_group):
        """Save progress to resume later."""
        progress_file = os.path.join(output_dir, f"{ethnic_group}_progress.json")
        with open(progress_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
    
    def load_progress(self, output_dir, ethnic_group):
        """Load previous progress."""
        progress_file = os.path.join(output_dir, f"{ethnic_group}_progress.json")
        if os.path.exists(progress_file):
            try:
                with open(progress_file, 'r') as f:
                    self.stats = json.load(f)
                logger.info(f"Resumed from previous progress: {len(self.stats['processed_files'])} files already processed")
                return True
            except:
                pass
        return False
    
    def load_image(self, image_path):
        """Load image with error handling."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                from PIL import Image
                pil_image = Image.open(image_path)
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            return image
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {str(e)}")
            return None
    
    def detect_face_landmarks(self, image):
        """Detect face landmarks using MediaPipe."""
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_image)
            
            if results.multi_face_landmarks:
                return results.multi_face_landmarks[0]
            return None
        except Exception as e:
            logger.warning(f"Face detection failed: {str(e)}")
            return None
    
    def extract_periorbital_region(self, image, landmarks):
        """Extract periorbital region from face landmarks."""
        try:
            h, w = image.shape[:2]
            
            landmark_points = []
            for idx in self.periorbital_indices:
                if idx < len(landmarks.landmark):
                    x = int(landmarks.landmark[idx].x * w)
                    y = int(landmarks.landmark[idx].y * h)
                    landmark_points.append((x, y))
            
            if len(landmark_points) < 3:
                return None
            
            xs = [p[0] for p in landmark_points]
            ys = [p[1] for p in landmark_points]
            
            x_min = max(0, min(xs) - self.padding)
            y_min = max(0, min(ys) - self.padding)
            x_max = min(w, max(xs) + self.padding)
            y_max = min(h, max(ys) + self.padding)
            
            min_size = 50
            if (x_max - x_min) < min_size:
                center_x = (x_min + x_max) // 2
                x_min = max(0, center_x - min_size // 2)
                x_max = min(w, center_x + min_size // 2)
            
            if (y_max - y_min) < min_size:
                center_y = (y_min + y_max) // 2
                y_min = max(0, center_y - min_size // 2)
                y_max = min(h, center_y + min_size // 2)
            
            cropped = image[y_min:y_max, x_min:x_max]
            return cropped
            
        except Exception as e:
            logger.warning(f"Periorbital extraction failed: {str(e)}")
            return None
    
    def process_image(self, input_path, output_path):
        """Process a single image."""
        try:
            image = self.load_image(input_path)
            if image is None:
                return False
            
            self.stats['total_processed'] += 1
            
            landmarks = self.detect_face_landmarks(image)
            if landmarks is None:
                self.stats['failed'] += 1
                return False
            
            self.stats['faces_detected'] += 1
            
            cropped_image = self.extract_periorbital_region(image, landmarks)
            if cropped_image is None:
                self.stats['failed'] += 1
                return False
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            success = cv2.imwrite(output_path, cropped_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if success:
                self.stats['successful_crops'] += 1
                return True
            else:
                self.stats['failed'] += 1
                return False
            
        except Exception as e:
            logger.error(f"Error processing {input_path}: {str(e)}")
            self.stats['failed'] += 1
            return False
    
    def process_ethnic_group(self, input_dir, output_dir, ethnic_group, resume=True):
        """Process a single ethnic group in batches."""
        ethnic_input_dir = os.path.join(input_dir, ethnic_group)
        ethnic_output_dir = os.path.join(output_dir, ethnic_group)
        
        if not os.path.exists(ethnic_input_dir):
            logger.warning(f"Directory not found: {ethnic_input_dir}")
            return
        
        print(f"\nProcessing {ethnic_group}...")
        
        # Load previous progress if resuming
        if resume:
            self.load_progress(output_dir, ethnic_group)
        
        # Get all image files
        all_image_files = [f for f in os.listdir(ethnic_input_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # Filter out already processed files
        remaining_files = [f for f in all_image_files if f not in self.stats['processed_files']]
        
        print(f"Total files: {len(all_image_files)}")
        print(f"Already processed: {len(all_image_files) - len(remaining_files)}")
        print(f"Remaining: {len(remaining_files)}")
        
        if not remaining_files:
            print(f"{ethnic_group} already completed!")
            return
        
        # Create output directory
        os.makedirs(ethnic_output_dir, exist_ok=True)
        
        # Process in batches
        batch_count = 0
        for i in range(0, len(remaining_files), self.batch_size):
            batch_files = remaining_files[i:i + self.batch_size]
            batch_count += 1
            
            print(f"\nProcessing batch {batch_count} ({len(batch_files)} images)...")
            start_time = time.time()
            
            for j, img_name in enumerate(batch_files):
                input_path = os.path.join(ethnic_input_dir, img_name)
                output_path = os.path.join(ethnic_output_dir, img_name)
                
                success = self.process_image(input_path, output_path)
                self.stats['processed_files'].append(img_name)
                
                # Progress update
                if (j + 1) % 10 == 0 or (j + 1) == len(batch_files):
                    print(f"  Batch progress: {j + 1}/{len(batch_files)}")
            
            batch_time = time.time() - start_time
            print(f"Batch {batch_count} completed in {batch_time:.1f} seconds")
            
            # Save progress after each batch
            self.save_progress(output_dir, ethnic_group)
            
            # Print current statistics
            success_rate = (self.stats['successful_crops'] / self.stats['total_processed'] * 100) if self.stats['total_processed'] > 0 else 0
            print(f"Current stats: {self.stats['successful_crops']} successful, {self.stats['failed']} failed ({success_rate:.1f}% success rate)")
            
            # Ask if user wants to continue
            if batch_count % 2 == 0:  # Every 2 batches
                response = input("Continue processing? (y/n): ").lower().strip()
                if response != 'y':
                    print("Processing paused. You can resume later by running the same command.")
                    break
        
        # Final statistics for this ethnic group
        print(f"\n{ethnic_group} completed!")
        print(f"Total processed: {self.stats['total_processed']}")
        print(f"Successful crops: {self.stats['successful_crops']}")
        print(f"Failed: {self.stats['failed']}")
        if self.stats['total_processed'] > 0:
            success_rate = (self.stats['successful_crops'] / self.stats['total_processed']) * 100
            print(f"Success rate: {success_rate:.1f}%")


def main():
    parser = argparse.ArgumentParser(description='Batch periorbital region cropping')
    parser.add_argument('--input-dir', required=True,
                       help='Input directory containing ethnic subdirectories')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory for cropped periorbital images')
    parser.add_argument('--ethnic-groups', nargs='+',
                       help='Specific ethnic groups to process (default: all)')
    parser.add_argument('--padding', type=int, default=20,
                       help='Padding around detected periorbital region (default: 20)')
    parser.add_argument('--batch-size', type=int, default=50,
                       help='Number of images to process in each batch (default: 50)')
    parser.add_argument('--no-resume', action='store_true',
                       help='Start fresh (ignore previous progress)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("BATCH PERIORBITAL REGION CROPPING")
    print("=" * 60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Ethnic groups: {args.ethnic_groups or 'All found'}")
    print(f"Padding: {args.padding} pixels")
    print(f"Batch size: {args.batch_size} images")
    print(f"Resume mode: {not args.no_resume}")
    print("=" * 60)
    
    try:
        # Get ethnic groups to process
        if args.ethnic_groups is None:
            args.ethnic_groups = [d for d in os.listdir(args.input_dir) 
                                if os.path.isdir(os.path.join(args.input_dir, d))]
        
        # Create cropper
        cropper = BatchPeriorbitalCropper(padding=args.padding, batch_size=args.batch_size)
        
        # Process each ethnic group
        for ethnic in args.ethnic_groups:
            cropper.process_ethnic_group(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                ethnic_group=ethnic,
                resume=not args.no_resume
            )
            
            # Reset stats for next group
            cropper.stats = {
                'total_processed': 0,
                'faces_detected': 0,
                'successful_crops': 0,
                'failed': 0,
                'processed_files': []
            }
        
        print("\n" + "=" * 60)
        print("ALL PROCESSING COMPLETED!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
        print("Progress has been saved. You can resume by running the same command.")
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
