#!/usr/bin/env python3
"""
Minimal test to debug console output issues
"""

import sys
import os

# Project imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("Testing console output...")
print("This should be visible!")

try:
    from ml_training.core.utils import TrainingLogger
    print("✓ TrainingLogger imported successfully")
    
    logger = TrainingLogger('test_logger')
    print("✓ TrainingLogger created successfully")
    
    logger.info("This is a test log message")
    print("✓ Log message sent")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("Test completed!")

