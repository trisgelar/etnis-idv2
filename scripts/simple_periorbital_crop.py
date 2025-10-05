#!/usr/bin/env python3
"""
Simple Periorbital Region Cropping Script

A lightweight version that crops periorbital regions without heavy ML dependencies.
"""

import cv2
import mediapipe as mp
import os
import argparse
from pathlib import Path
import numpy as np
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class SimplePeriorbitalCropper:
    """Simple periorbital region cropper using MediaPipe."""
    
    def __init__(self, padding=20):
        self.padding = padding
        
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Periorbital landmark indices (around eyes and nose bridge)
        self.periorbital_indices = [
            # Left eye region
            33, 133, 160, 159, 158, 144, 145, 153, 154, 155,
            # Right eye region  
            362, 263, 387, 386, 385, 373, 374, 380, 381, 382,
            # Nose bridge
            1,
            # Additional points for wider periorbital region
            10, 151, 152, 156, 157, 161, 162, 163, 164, 165
        ]
        
        # Statistics
        self.stats = {
            'total_processed': 0,
            'faces_detected': 0,
            'successful_crops': 0,
            'failed': 0
        }
    
    def load_image(self, image_path):
        """Load image with error handling."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                # Try with PIL as fallback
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
            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process the image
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
            
            # Get landmark coordinates
            landmark_points = []
            for idx in self.periorbital_indices:
                if idx < len(landmarks.landmark):
                    x = int(landmarks.landmark[idx].x * w)
                    y = int(landmarks.landmark[idx].y * h)
                    landmark_points.append((x, y))
            
            if len(landmark_points) < 3:
                return None
            
            # Calculate bounding box
            xs = [p[0] for p in landmark_points]
            ys = [p[1] for p in landmark_points]
            
            x_min = max(0, min(xs) - self.padding)
            y_min = max(0, min(ys) - self.padding)
            x_max = min(w, max(xs) + self.padding)
            y_max = min(h, max(ys) + self.padding)
            
            # Ensure minimum size
            min_size = 50
            if (x_max - x_min) < min_size:
                center_x = (x_min + x_max) // 2
                x_min = max(0, center_x - min_size // 2)
                x_max = min(w, center_x + min_size // 2)
            
            if (y_max - y_min) < min_size:
                center_y = (y_min + y_max) // 2
                y_min = max(0, center_y - min_size // 2)
                y_max = min(h, center_y + min_size // 2)
            
            # Crop the region
            cropped = image[y_min:y_max, x_min:x_max]
            return cropped
            
        except Exception as e:
            logger.warning(f"Periorbital extraction failed: {str(e)}")
            return None
    
    def process_image(self, input_path, output_path):
        """Process a single image."""
        try:
            # Load image
            image = self.load_image(input_path)
            if image is None:
                return False
            
            self.stats['total_processed'] += 1
            
            # Detect face landmarks
            landmarks = self.detect_face_landmarks(image)
            if landmarks is None:
                self.stats['failed'] += 1
                return False
            
            self.stats['faces_detected'] += 1
            
            # Extract periorbital region
            cropped_image = self.extract_periorbital_region(image, landmarks)
            if cropped_image is None:
                self.stats['failed'] += 1
                return False
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save cropped image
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
    
    def process_directory(self, input_dir, output_dir, ethnic_groups=None, append_mode=False):
        """Process all images in directory."""
        print("=" * 60)
        print("SIMPLE PERIORBITAL REGION CROPPING")
        print("=" * 60)
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Ethnic groups: {ethnic_groups or 'All found'}")
        print(f"Padding: {self.padding} pixels")
        print(f"Append mode: {append_mode}")
        print("=" * 60)
        
        # Get ethnic groups to process
        if ethnic_groups is None:
            ethnic_groups = [d for d in os.listdir(input_dir) 
                           if os.path.isdir(os.path.join(input_dir, d))]
        
        total_processed = 0
        for ethnic in ethnic_groups:
            ethnic_input_dir = os.path.join(input_dir, ethnic)
            ethnic_output_dir = os.path.join(output_dir, ethnic)
            
            if not os.path.exists(ethnic_input_dir):
                logger.warning(f"Directory not found: {ethnic_input_dir}")
                continue
            
            print(f"\nProcessing {ethnic}...")
            
            # Get all image files
            image_files = [f for f in os.listdir(ethnic_input_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            print(f"Found {len(image_files)} images")
            
            # Create output directory
            os.makedirs(ethnic_output_dir, exist_ok=True)
            
            # Process each image
            processed_count = 0
            for i, img_name in enumerate(image_files):
                input_path = os.path.join(ethnic_input_dir, img_name)
                output_path = os.path.join(ethnic_output_dir, img_name)
                
                # Skip if file already exists in append mode
                if append_mode and os.path.exists(output_path):
                    processed_count += 1
                    continue
                
                success = self.process_image(input_path, output_path)
                if success:
                    processed_count += 1
                
                # Progress update
                if (i + 1) % 50 == 0 or (i + 1) == len(image_files):
                    print(f"  Processed {i + 1}/{len(image_files)} images")
            
            total_processed += processed_count
            print(f"{ethnic} completed: {processed_count} images processed")
        
        # Print final statistics
        print("\n" + "=" * 60)
        print("FINAL STATISTICS")
        print("=" * 60)
        print(f"Total processed: {self.stats['total_processed']}")
        print(f"Faces detected: {self.stats['faces_detected']}")
        print(f"Successful crops: {self.stats['successful_crops']}")
        print(f"Failed: {self.stats['failed']}")
        if self.stats['total_processed'] > 0:
            success_rate = (self.stats['successful_crops'] / self.stats['total_processed']) * 100
            print(f"Success rate: {success_rate:.1f}%")
        print("=" * 60)
        print(f"Processing completed! Results saved to: {output_dir}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Simple periorbital region cropping')
    parser.add_argument('--input-dir', required=True,
                       help='Input directory containing ethnic subdirectories')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory for cropped periorbital images')
    parser.add_argument('--ethnic-groups', nargs='+',
                       help='Specific ethnic groups to process (default: all)')
    parser.add_argument('--padding', type=int, default=20,
                       help='Padding around detected periorbital region (default: 20)')
    parser.add_argument('--append', action='store_true',
                       help='Append to existing output directory (skip existing files)')
    
    args = parser.parse_args()
    
    try:
        # Create cropper and process
        cropper = SimplePeriorbitalCropper(padding=args.padding)
        cropper.process_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            ethnic_groups=args.ethnic_groups,
            append_mode=args.append
        )
        
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        raise


if __name__ == '__main__':
    print("Script starting...")
    main()
    print("Script completed!")
