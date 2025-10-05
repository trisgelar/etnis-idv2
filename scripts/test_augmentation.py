#!/usr/bin/env python3
"""
Simple test script to debug augmentation issues
"""

import os
import sys
from pathlib import Path

# Project imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("Testing augmentation script...")
print(f"Project root: {PROJECT_ROOT}")

# Test imports
try:
    from ml_training.core.utils import TrainingLogger, ProgressTracker
    print("✓ Successfully imported TrainingLogger and ProgressTracker")
except Exception as e:
    print(f"✗ Failed to import utils: {e}")
    sys.exit(1)

# Test basic functionality
try:
    logger = TrainingLogger('test_augmentation')
    progress = ProgressTracker(logger)
    print("✓ Successfully created logger and progress tracker")
except Exception as e:
    print(f"✗ Failed to create logger: {e}")
    sys.exit(1)

# Test directory access
input_dir = "dataset/raw"
output_dir = "dataset/raw_augmented_test"

print(f"Input directory: {input_dir}")
print(f"Output directory: {output_dir}")

if os.path.exists(input_dir):
    print("✓ Input directory exists")
    
    # List ethnic groups
    ethnic_groups = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    print(f"Found ethnic groups: {ethnic_groups}")
    
    # Check Ambon specifically
    ambon_dir = os.path.join(input_dir, "ambon")
    if os.path.exists(ambon_dir):
        ambon_files = list(Path(ambon_dir).glob("*.jpg")) + list(Path(ambon_dir).glob("*.png"))
        print(f"Ambon directory has {len(ambon_files)} images")
        for i, file in enumerate(ambon_files[:3]):  # Show first 3 files
            print(f"  {i+1}: {file.name}")
    else:
        print("✗ Ambon directory not found")
else:
    print("✗ Input directory does not exist")

# Test output directory creation
try:
    os.makedirs(output_dir, exist_ok=True)
    print("✓ Output directory created/verified")
except Exception as e:
    print(f"✗ Failed to create output directory: {e}")

print("Test completed successfully!")

