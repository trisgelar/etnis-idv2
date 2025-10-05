# Periorbital Region Cropping Integration

## Overview

This document describes the integration of periorbital (eye region) cropping functionality into the ethnic detection codebase. The system uses MediaPipe face mesh landmarks to automatically detect and crop the periorbital regions from face images, creating a specialized dataset for eye-based ethnic classification.

## Features

### 1. Automated Periorbital Detection
- Uses MediaPipe face mesh with 468 facial landmarks
- Focuses on eye region landmarks for precise periorbital detection
- Includes padding around detected regions for context
- Handles multiple face orientations and lighting conditions

### 2. Batch Processing
- Processes entire directory structures with ethnic subdirectories
- Supports both existing periorbital data and new ethnic groups
- Progress tracking and comprehensive logging
- Resume functionality for interrupted processing

### 3. Dataset Management
- Creates `dataset_periorbitalv2` combining existing and new data
- Supports new ethnic groups: Bali, Batak, Papua, Ambon
- Maintains original ethnic group structure
- Generates dataset summaries and statistics

## Scripts

### 1. `scripts/crop_periorbital_regions.py`
Main cropping script with the following features:

**Usage:**
```bash
# Process specific ethnic groups
python scripts/crop_periorbital_regions.py --input-dir dataset/dataset_holistik --output-dir dataset_periorbitalv2 --ethnic-groups Bali Batak Papua Ambon

# Process all ethnic groups
python scripts/crop_periorbital_regions.py --input-dir dataset/dataset_holistik --output-dir dataset_periorbitalv2

# Append to existing dataset
python scripts/crop_periorbital_regions.py --input-dir dataset/dataset_holistik --output-dir dataset_periorbitalv2 --append
```

**Parameters:**
- `--input-dir`: Source directory containing ethnic subdirectories
- `--output-dir`: Target directory for cropped images
- `--ethnic-groups`: Specific ethnic groups to process (optional)
- `--padding`: Padding around detected region (default: 40 pixels)
- `--append`: Append mode to skip existing files
- `--log-level`: Logging verbosity (DEBUG, INFO, WARNING, ERROR)

### 2. `scripts/create_periorbitalv2_dataset.py`
Comprehensive dataset creation script:

**Usage:**
```bash
# Create complete periorbital v2 dataset
python scripts/create_periorbitalv2_dataset.py

# Custom paths and ethnic groups
python scripts/create_periorbitalv2_dataset.py --existing-periorbital dataset/dataset_periorbital --holistic-source dataset/dataset_holistik --output-dir dataset_periorbitalv2 --new-ethnic-groups Bali Batak Papua Ambon
```

**Features:**
- Copies existing periorbital data (Banjar, Bugis, Javanese, Malay, Sundanese)
- Processes new ethnic groups from holistic dataset
- Creates dataset summary with statistics
- Handles file conflicts and duplicates

### 3. `scripts/run_periorbital_cropping.bat`
Windows batch script for easy execution:
```bash
scripts\run_periorbital_cropping.bat
```

## Technical Implementation

### Periorbital Landmark Detection
The system uses MediaPipe face mesh landmarks for precise eye region detection:

```python
# Key landmarks for periorbital region
periorbital_landmarks = [
    # Left eye landmarks
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    # Right eye landmarks  
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    # Context landmarks
    1, 10  # Nose tip and chin
]
```

### Cropping Algorithm
1. **Face Detection**: Uses MediaPipe to detect face landmarks
2. **Landmark Extraction**: Extracts periorbital-specific landmarks
3. **Bounding Box**: Calculates bounding box with configurable padding
4. **Validation**: Ensures minimum crop size and valid dimensions
5. **Saving**: Saves cropped region maintaining original format

### Error Handling
- **Face Detection Failures**: Logs warnings for images without detectable faces
- **Invalid Crops**: Validates crop dimensions and content
- **File I/O Errors**: Handles permission and disk space issues
- **Progress Tracking**: Resumable processing with detailed statistics

## Dataset Structure

### Input Structure
```
dataset/
├── dataset_holistik/          # Source holistic dataset
│   ├── Banjar/
│   ├── Bugis/
│   ├── Javanese/
│   ├── Malay/
│   ├── Sundanese/
│   ├── Bali/                  # New ethnic groups
│   ├── Batak/
│   ├── Papua/
│   └── Ambon/
└── dataset_periorbital/       # Existing periorbital data
    ├── Banjar/
    ├── Bugis/
    ├── Javanese/
    ├── Malay/
    └── Sundanese/
```

### Output Structure
```
dataset_periorbitalv2/         # New combined dataset
├── Banjar/                    # From existing periorbital
├── Bugis/                     # From existing periorbital
├── Javanese/                  # From existing periorbital
├── Malay/                     # From existing periorbital
├── Sundanese/                 # From existing periorbital
├── Bali/                      # Newly cropped
├── Batak/                     # Newly cropped
├── Papua/                     # Newly cropped
├── Ambon/                     # Newly cropped
└── dataset_summary.txt        # Statistics and summary
```

## Integration with ML Pipeline

### Feature Extraction Compatibility
The cropped periorbital images are compatible with existing feature extractors:
- **GLCM**: Grayscale texture analysis
- **LBP**: Local Binary Pattern variants
- **HOG**: Histogram of Oriented Gradients
- **Color Histograms**: HSV color analysis

### Training Pipeline Integration
```python
# Use periorbital v2 dataset in training
data_path = "dataset_periorbitalv2"
loader = DataLoader(logger, progress)
images, labels, metadata = loader.load_data(data_path)
```

## Performance Considerations

### Processing Speed
- **MediaPipe Optimization**: Uses static image mode for batch processing
- **Parallel Processing**: Can be extended with multiprocessing
- **Memory Management**: Processes images individually to minimize memory usage

### Quality Control
- **Detection Confidence**: Configurable confidence thresholds
- **Crop Validation**: Minimum size requirements and aspect ratio checks
- **Statistics Tracking**: Success rates and failure analysis

## Dependencies

### Required Packages
```txt
mediapipe==0.10.14
opencv-python==4.12.0.88
numpy==2.2.6
```

### Installation
```bash
pip install mediapipe==0.10.14
```

## Usage Examples

### Example 1: Process New Ethnic Groups Only
```bash
python scripts/crop_periorbital_regions.py \
    --input-dir dataset/dataset_holistik \
    --output-dir dataset_periorbitalv2 \
    --ethnic-groups Bali Batak Papua Ambon \
    --padding 50
```

### Example 2: Create Complete Dataset
```bash
python scripts/create_periorbitalv2_dataset.py \
    --existing-periorbital dataset/dataset_periorbital \
    --holistic-source dataset/dataset_holistik \
    --output-dir dataset_periorbitalv2
```

### Example 3: Resume Interrupted Processing
```bash
python scripts/crop_periorbital_regions.py \
    --input-dir dataset/dataset_holistik \
    --output-dir dataset_periorbitalv2 \
    --append
```

## Monitoring and Logging

### Log Output
```
INFO: Starting periorbital cropping from dataset/dataset_holistik to dataset_periorbitalv2
INFO: Processing ethnic groups: ['Bali', 'Batak', 'Papua', 'Ambon']
INFO: Processing 150 images for Bali
INFO: Processing 120 images for Batak
INFO: Processing 200 images for Papua
INFO: Processing 180 images for Ambon
INFO: === Processing Statistics ===
INFO: Total processed: 650
INFO: Successful crops: 620
INFO: Failed detections: 25
INFO: Failed crops: 5
INFO: Success rate: 95.38%
```

### Dataset Summary
```
Periorbital v2 Dataset Summary
========================================

Total ethnic groups: 9
Total images: 3,250

Ethnic groups:
  Ambon: 180 images
  Bali: 150 images
  Banjar: 400 images
  Batak: 120 images
  Bugis: 350 images
  Javanese: 500 images
  Malay: 300 images
  Papua: 200 images
  Sundanese: 450 images
```

## Future Enhancements

### Planned Features
1. **Multi-face Detection**: Handle images with multiple faces
2. **Quality Assessment**: Automatic quality scoring for cropped regions
3. **Augmentation**: Data augmentation for periorbital regions
4. **Visualization**: Preview cropped regions before batch processing
5. **GPU Acceleration**: CUDA support for faster processing

### Integration Opportunities
1. **Real-time Processing**: Web interface for live cropping
2. **Mobile Support**: Android/iOS integration with MediaPipe
3. **Cloud Processing**: Distributed processing for large datasets
4. **Quality Metrics**: Automated quality assessment and filtering

## Troubleshooting

### Common Issues

**1. MediaPipe Installation**
```bash
# If MediaPipe fails to install
pip install --upgrade pip
pip install mediapipe==0.10.14
```

**2. Face Detection Failures**
- Check image quality and lighting
- Verify face is clearly visible
- Try different padding values
- Review detection confidence thresholds

**3. Memory Issues**
- Process smaller batches
- Reduce image resolution before cropping
- Monitor system memory usage

**4. File Permission Errors**
- Ensure write permissions for output directory
- Check disk space availability
- Verify file path lengths (Windows limitation)

### Debug Mode
```bash
python scripts/crop_periorbital_regions.py \
    --input-dir dataset/dataset_holistik \
    --output-dir dataset_periorbitalv2 \
    --log-level DEBUG
```

## Conclusion

The periorbital cropping integration provides a robust, automated solution for creating specialized eye-region datasets. The system maintains compatibility with existing ML pipelines while supporting new ethnic groups and providing comprehensive monitoring and error handling.

The modular design allows for easy extension and customization, making it suitable for various research and production scenarios in ethnic classification and facial analysis.
