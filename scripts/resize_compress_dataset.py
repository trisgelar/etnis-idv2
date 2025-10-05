#!/usr/bin/env python3
"""
Dataset Resizing and Compression Script

This script resizes and compresses the augmented dataset to match the size
characteristics of the holistik dataset (~17.6 KB per image).

Usage:
    python scripts/resize_compress_dataset.py --input-dir dataset/raw_augmented --output-dir dataset/raw_augmented_compressed
"""

import os
import cv2
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Dict
import shutil

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.utils import TrainingLogger, ProgressTracker


class DatasetResizer:
    """Resize and compress dataset to match holistik dataset characteristics."""
    
    def __init__(self, logger: TrainingLogger, progress: ProgressTracker):
        self.logger = logger
        self.progress = progress
        
        # Target characteristics based on holistik dataset
        self.target_size = (224, 224)  # Standard size for ML models
        self.target_quality = 75  # JPEG quality (0-100)
        self.target_format = 'jpg'  # Convert all to JPG
        self.target_size_kb = 17.6  # Target size per image in KB
        
        # Statistics tracking
        self.stats = {
            'total_processed': 0,
            'total_original_size': 0,
            'total_compressed_size': 0,
            'conversions': {'png_to_jpg': 0, 'jpg_recompressed': 0}
        }
    
    def load_image(self, image_path: str) -> np.ndarray:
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
            self.logger.error(f"Failed to load image {image_path}: {str(e)}")
            return None
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize image to target dimensions."""
        if image is None:
            return None
        
        # Use INTER_AREA for downsampling (better quality)
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        return resized
    
    def compress_image(self, image: np.ndarray, quality: int) -> bytes:
        """Compress image to target quality."""
        if image is None:
            return None
        
        # Encode as JPEG with specified quality
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        success, encoded_img = cv2.imencode('.jpg', image, encode_params)
        
        if success:
            return encoded_img.tobytes()
        else:
            return None
    
    def get_file_size_kb(self, file_path: str) -> float:
        """Get file size in KB."""
        try:
            size_bytes = os.path.getsize(file_path)
            return size_bytes / 1024.0
        except:
            return 0.0
    
    def optimize_quality(self, image: np.ndarray, target_size_kb: float) -> int:
        """Find optimal JPEG quality to achieve target file size."""
        if image is None:
            return self.target_quality
        
        # Test different quality levels
        for quality in range(95, 20, -5):
            compressed = self.compress_image(image, quality)
            if compressed:
                size_kb = len(compressed) / 1024.0
                if size_kb <= target_size_kb:
                    return quality
        
        # If no quality level achieves target, return minimum
        return 25
    
    def process_image(self, input_path: str, output_path: str) -> Dict[str, any]:
        """Process a single image: resize, compress, and save."""
        result = {
            'success': False,
            'original_size_kb': 0,
            'compressed_size_kb': 0,
            'quality_used': 0,
            'conversion_type': 'none'
        }
        
        try:
            # Get original file size
            result['original_size_kb'] = self.get_file_size_kb(input_path)
            
            # Load image
            image = self.load_image(input_path)
            if image is None:
                return result
            
            # Resize image
            resized_image = self.resize_image(image, self.target_size)
            if resized_image is None:
                return result
            
            # Determine conversion type
            input_ext = Path(input_path).suffix.lower()
            if input_ext == '.png':
                result['conversion_type'] = 'png_to_jpg'
                self.stats['conversions']['png_to_jpg'] += 1
            else:
                result['conversion_type'] = 'jpg_recompressed'
                self.stats['conversions']['jpg_recompressed'] += 1
            
            # Find optimal quality
            optimal_quality = self.optimize_quality(resized_image, self.target_size_kb)
            result['quality_used'] = optimal_quality
            
            # Compress and save
            compressed_data = self.compress_image(resized_image, optimal_quality)
            if compressed_data:
                # Ensure output directory exists
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                # Save compressed image
                with open(output_path, 'wb') as f:
                    f.write(compressed_data)
                
                result['compressed_size_kb'] = self.get_file_size_kb(output_path)
                result['success'] = True
                
                # Update statistics
                self.stats['total_processed'] += 1
                self.stats['total_original_size'] += result['original_size_kb']
                self.stats['total_compressed_size'] += result['compressed_size_kb']
            
        except Exception as e:
            self.logger.error(f"Error processing {input_path}: {str(e)}")
        
        return result
    
    def process_ethnic_group(self, input_dir: str, output_dir: str, ethnic_name: str) -> Dict[str, any]:
        """Process all images in an ethnic group."""
        ethnic_input_dir = os.path.join(input_dir, ethnic_name)
        ethnic_output_dir = os.path.join(output_dir, ethnic_name)
        
        if not os.path.exists(ethnic_input_dir):
            self.logger.warning(f"Input directory not found: {ethnic_input_dir}")
            return {}
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(ethnic_input_dir).glob(ext))
        
        total_files = len(image_files)
        self.logger.info(f"Processing {ethnic_name}: {total_files} images")
        
        # Create output directory
        os.makedirs(ethnic_output_dir, exist_ok=True)
        
        # Process each image
        processed_count = 0
        failed_count = 0
        group_stats = {
            'total_files': total_files,
            'processed': 0,
            'failed': 0,
            'original_size_mb': 0,
            'compressed_size_mb': 0,
            'compression_ratio': 0
        }
        
        for i, image_path in enumerate(image_files):
            # Create output filename (convert to .jpg)
            output_filename = Path(image_path).stem + '.jpg'
            output_path = os.path.join(ethnic_output_dir, output_filename)
            
            # Process image
            result = self.process_image(str(image_path), output_path)
            
            if result['success']:
                processed_count += 1
                group_stats['original_size_mb'] += result['original_size_kb'] / 1024.0
                group_stats['compressed_size_mb'] += result['compressed_size_kb'] / 1024.0
            else:
                failed_count += 1
            
            # Progress update
            if (i + 1) % 50 == 0 or (i + 1) == total_files:
                self.logger.info(f"{ethnic_name}: Processed {i + 1}/{total_files} images")
        
        # Calculate final statistics
        group_stats['processed'] = processed_count
        group_stats['failed'] = failed_count
        
        if group_stats['original_size_mb'] > 0:
            group_stats['compression_ratio'] = (
                group_stats['compressed_size_mb'] / group_stats['original_size_mb']
            )
        
        self.logger.info(f"{ethnic_name} completed: {processed_count} processed, {failed_count} failed")
        self.logger.info(f"  Original size: {group_stats['original_size_mb']:.1f} MB")
        self.logger.info(f"  Compressed size: {group_stats['compressed_size_mb']:.1f} MB")
        self.logger.info(f"  Compression ratio: {group_stats['compression_ratio']:.2f}")
        
        return group_stats


def main():
    parser = argparse.ArgumentParser(description='Resize and compress augmented dataset')
    parser.add_argument('--input-dir', default='dataset/raw_augmented',
                       help='Input directory containing ethnic subdirectories')
    parser.add_argument('--output-dir', default='dataset/raw_augmented_compressed',
                       help='Output directory for compressed dataset')
    parser.add_argument('--target-size', default='224x224',
                       help='Target image size (width x height)')
    parser.add_argument('--target-quality', type=int, default=75,
                       help='Target JPEG quality (0-100)')
    parser.add_argument('--target-size-kb', type=float, default=17.6,
                       help='Target file size per image in KB')
    parser.add_argument('--ethnic-groups', nargs='+', 
                       default=['ambon', 'bali', 'batak', 'papua'],
                       help='Ethnic groups to process')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Parse target size
    try:
        width, height = map(int, args.target_size.split('x'))
        target_size = (width, height)
    except:
        target_size = (224, 224)
    
    # Setup logging
    import logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = TrainingLogger('dataset_resizer', console_level=log_level)
    progress = ProgressTracker(logger)
    
    # Add console output
    print("=" * 60)
    print("DATASET RESIZING AND COMPRESSION")
    print("=" * 60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target size: {target_size[0]}x{target_size[1]}")
    print(f"Target quality: {args.target_quality}")
    print(f"Target size per image: {args.target_size_kb} KB")
    print(f"Ethnic groups: {', '.join(args.ethnic_groups)}")
    print("=" * 60)
    
    try:
        # Create resizer
        resizer = DatasetResizer(logger, progress)
        resizer.target_size = target_size
        resizer.target_quality = args.target_quality
        resizer.target_size_kb = args.target_size_kb
        
        # Process each ethnic group
        total_stats = {}
        for ethnic in args.ethnic_groups:
            print(f"\nProcessing ethnic group: {ethnic}")
            stats = resizer.process_ethnic_group(
                args.input_dir, args.output_dir, ethnic
            )
            total_stats[ethnic] = stats
        
        # Print final summary
        print("\n" + "=" * 60)
        print("FINAL COMPRESSION SUMMARY")
        print("=" * 60)
        
        total_original_mb = 0
        total_compressed_mb = 0
        total_processed = 0
        
        for ethnic, stats in total_stats.items():
            print(f"{ethnic}:")
            print(f"  Processed: {stats.get('processed', 0)}/{stats.get('total_files', 0)} images")
            print(f"  Original: {stats.get('original_size_mb', 0):.1f} MB")
            print(f"  Compressed: {stats.get('compressed_size_mb', 0):.1f} MB")
            print(f"  Ratio: {stats.get('compression_ratio', 0):.2f}")
            
            total_original_mb += stats.get('original_size_mb', 0)
            total_compressed_mb += stats.get('compressed_size_mb', 0)
            total_processed += stats.get('processed', 0)
        
        print("-" * 60)
        print(f"TOTAL:")
        print(f"  Processed: {total_processed} images")
        print(f"  Original: {total_original_mb:.1f} MB")
        print(f"  Compressed: {total_compressed_mb:.1f} MB")
        print(f"  Overall ratio: {total_compressed_mb/total_original_mb:.2f}")
        print(f"  Space saved: {total_original_mb - total_compressed_mb:.1f} MB")
        print("=" * 60)
        print(f"Compression completed! Results saved to: {args.output_dir}")
        print("=" * 60)
        
        logger.info("=== Final Compression Summary ===")
        logger.info(f"Total processed: {total_processed} images")
        logger.info(f"Original size: {total_original_mb:.1f} MB")
        logger.info(f"Compressed size: {total_compressed_mb:.1f} MB")
        logger.info(f"Compression ratio: {total_compressed_mb/total_original_mb:.2f}")
        logger.info(f"Space saved: {total_original_mb - total_compressed_mb:.1f} MB")
        
    except Exception as e:
        logger.error(f"Compression failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
