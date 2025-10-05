#!/usr/bin/env python3
"""
Hierarchical Ethnic Classification Test

This script tests hierarchical ethnic classification with 9 ethnic groups mapped to 3 Indonesian regions:
- Level 1: 9 ethnic groups (fine-grained)
- Level 2: 3 Indonesian regions (coarse-grained)

Ethnic to Region Mapping:
- Indonesia Barat (West): Batak, Sundanese, Javanese
- Indonesia Tengah (Central): Bali, Banjar, Malay  
- Indonesia Timur (East): Bugis, Ambon, Papua

Usage:
    python tests/solid/test_hierarchical_ethnic_classification.py --dataset-path dataset/dataset_periorbitalv2
"""

import os
import sys
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
from datetime import datetime

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# We'll create a custom data loader for 9 ethnic groups
import cv2
from ml_training.core.preprocessors import GLCMPreprocessor, ColorHistogramPreprocessor
from ml_training.core.feature_extractors import (
    GLCFeatureExtractor, ColorHistogramFeatureExtractor, CombinedFeatureExtractor
)
from ml_training.core.model_trainers import ModelFactory
from ml_training.core.utils import TrainingLogger, ProgressTracker, ModelSaver
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


class CustomDataLoader:
    """Custom data loader for 9 ethnic groups"""
    
    def __init__(self, logger: TrainingLogger):
        self.logger = logger
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp']
        
    def load_data(self, data_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Load ethnicity data from directory structure"""
        self.logger.info(f"Loading data from: {data_path}")
        
        if not os.path.exists(data_path):
            error_msg = f"Dataset directory '{data_path}' does not exist!"
            self.logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        images, labels, paths, names, folders = self._load_images_from_directory(data_path)
        
        if len(images) == 0:
            error_msg = "No valid images found in dataset!"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Convert to numpy arrays
        try:
            images = np.array(images)
            labels = np.array(labels)
        except Exception as e:
            self.logger.error(f"Error converting to numpy arrays: {e}")
            raise
        
        # Create metadata
        metadata = self._create_metadata(images, labels, paths, names, folders)
        
        self.logger.info(f"Successfully loaded {len(images)} images from {len(np.unique(labels))} classes")
        return images, labels, metadata
    
    def _load_images_from_directory(self, data_path: str) -> Tuple[List, List, List, List, List]:
        """Load images from directory structure"""
        images = []
        labels = []
        paths = []
        names = []
        folders = []
        
        # Get all class directories
        class_dirs = [d for d in os.listdir(data_path) 
                     if os.path.isdir(os.path.join(data_path, d))]
        class_dirs.sort()
        
        self.logger.info(f"Found classes: {class_dirs}")
        
        for class_idx, class_name in enumerate(class_dirs):
            class_path = os.path.join(data_path, class_name)
            class_images = self._load_images_from_class(class_path, class_name, class_idx)
            
            for img_data in class_images:
                images.append(img_data['image'])
                labels.append(img_data['label'])
                paths.append(img_data['path'])
                names.append(img_data['name'])
                folders.append(img_data['folder'])
        
        return images, labels, paths, names, folders
    
    def _load_images_from_class(self, class_path: str, class_name: str, class_idx: int) -> List[Dict]:
        """Load images from a specific class directory"""
        class_images = []
        
        # Get all image files
        image_files = [f for f in os.listdir(class_path)
                      if any(f.lower().endswith(ext) for ext in self.supported_formats)]
        
        self.logger.info(f"{class_name}: {len(image_files)} images")
        
        for img_name in image_files:
            img_path = os.path.join(class_path, img_name)
            
            try:
                # Load image
                image = cv2.imread(img_path)
                if image is None:
                    self.logger.warning(f"Could not load image: {img_path}")
                    continue
                
                # Resize to standard size
                image = cv2.resize(image, (400, 200))
                
                class_images.append({
                    'image': image,
                    'label': class_idx,
                    'path': img_path,
                    'name': img_name,
                    'folder': class_name
                })
                
            except Exception as e:
                self.logger.warning(f"Error loading {img_path}: {e}")
                continue
        
        return class_images
    
    def _create_metadata(self, images: np.ndarray, labels: np.ndarray, 
                        paths: List, names: List, folders: List) -> Dict[str, Any]:
        """Create metadata dictionary"""
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        return {
            'total_samples': len(images),
            'n_classes': len(unique_labels),
            'class_distribution': dict(zip(unique_labels, counts)),
            'image_shape': images[0].shape if len(images) > 0 else None,
            'paths': paths,
            'names': names,
            'folders': folders
        }


class HierarchicalEthnicClassifier:
    """Hierarchical ethnic classification system."""
    
    def __init__(self, logger: TrainingLogger, progress: ProgressTracker):
        self.logger = logger
        self.progress = progress
        
        # Ethnic to region mapping
        self.ethnic_to_region = {
            # Indonesia Barat (West)
            'Batak': 'Indonesia_Barat',
            'Sundanese': 'Indonesia_Barat', 
            'Javanese': 'Indonesia_Barat',
            
            # Indonesia Tengah (Central)
            'Bali': 'Indonesia_Tengah',
            'Banjar': 'Indonesia_Tengah',
            'Malay': 'Indonesia_Tengah',
            
            # Indonesia Timur (East)
            'Bugis': 'Indonesia_Timur',
            'Ambon': 'Indonesia_Timur',
            'Papua': 'Indonesia_Timur'
        }
        
        # Reverse mapping for region to ethnic groups
        self.region_to_ethnics = {}
        for ethnic, region in self.ethnic_to_region.items():
            if region not in self.region_to_ethnics:
                self.region_to_ethnics[region] = []
            self.region_to_ethnics[region].append(ethnic)
        
        self.logger.info(f"Ethnic to region mapping: {self.ethnic_to_region}")
        self.logger.info(f"Region to ethnics mapping: {self.region_to_ethnics}")
        
        # Models and encoders
        self.ethnic_model = None
        self.region_model = None
        self.ethnic_encoder = LabelEncoder()
        self.region_encoder = LabelEncoder()
        
        # Feature extractors
        self.feature_extractor = None
        
        # Results storage
        self.results = {
            'ethnic_classification': {},
            'region_classification': {},
            'hierarchical_pipeline': {},
            'dataset_info': {}
        }
    
    def load_and_prepare_data(self, data_path: str, sample_size: int = None) -> Dict[str, np.ndarray]:
        """Load and prepare data for hierarchical classification."""
        self.logger.info(f"Loading data from: {data_path}")
        
        # Load data using custom data loader for 9 ethnic groups
        data_loader = CustomDataLoader(self.logger)
        images, labels, metadata = data_loader.load_data(data_path)
        
        self.logger.info(f"Loaded {len(images)} images")
        
        # Convert numeric labels to ethnic names using folder names from metadata
        ethnic_names = []
        for label_idx in labels:
            folder_name = metadata['folders'][np.where(labels == label_idx)[0][0]]
            ethnic_names.append(folder_name)
        
        ethnic_names = np.array(ethnic_names)
        self.logger.info(f"Unique ethnic groups: {sorted(np.unique(ethnic_names))}")
        
        # Create region labels first
        region_labels = np.array([self.ethnic_to_region.get(ethnic, 'Unknown') for ethnic in ethnic_names])
        
        # Sample data if requested (for faster testing)
        if sample_size and len(images) > sample_size:
            self.logger.info(f"Sampling {sample_size} images from {len(images)} for faster processing...")
            # Stratified sampling to maintain class distribution
            from sklearn.model_selection import train_test_split
            indices = np.arange(len(images))
            _, sampled_indices, _, sampled_labels = train_test_split(
                indices, ethnic_names, test_size=sample_size, 
                random_state=42, stratify=ethnic_names
            )
            images = images[sampled_indices]
            ethnic_names = sampled_labels
            region_labels = region_labels[sampled_indices]
            self.logger.info(f"Sampled {len(images)} images")
        
        # Verify all ethnic groups are in our mapping
        unique_ethnics = set(np.unique(ethnic_names))
        mapped_ethnics = set(self.ethnic_to_region.keys())
        
        missing_ethnics = unique_ethnics - mapped_ethnics
        if missing_ethnics:
            self.logger.warning(f"Missing ethnic groups in mapping: {missing_ethnics}")
        
        extra_ethnics = mapped_ethnics - unique_ethnics
        if extra_ethnics:
            self.logger.warning(f"Extra ethnic groups in mapping: {extra_ethnics}")
        
        # Store dataset info
        self.results['dataset_info'] = {
            'total_samples': len(images),
            'ethnic_groups': sorted(unique_ethnics),
            'regions': sorted(np.unique(region_labels)),
            'ethnic_counts': {ethnic: int(np.sum(ethnic_names == ethnic)) for ethnic in unique_ethnics},
            'region_counts': {region: int(np.sum(region_labels == region)) for region in np.unique(region_labels)}
        }
        
        self.logger.info("Dataset info:")
        for key, value in self.results['dataset_info'].items():
            self.logger.info(f"  {key}: {value}")
        
        return {
            'images': images,
            'ethnic_labels': ethnic_names,
            'region_labels': region_labels,
            'metadata': metadata
        }
    
    def extract_features(self, images: np.ndarray) -> np.ndarray:
        """Extract features from images."""
        self.logger.info("Extracting features...")
        
        # Create feature extractors with optimized parameters for faster processing
        glcm_extractor = GLCFeatureExtractor(self.logger)
        color_extractor = ColorHistogramFeatureExtractor(self.logger)
        
        # Optimize GLCM parameters for faster processing
        glcm_extractor.distances = [1]  # Only use distance 1
        glcm_extractor.angles = [0]     # Only use 0 degree angle
        glcm_extractor.levels = 64      # Reduce from 256 to 64 levels
        
        # Create combined feature extractor
        self.feature_extractor = CombinedFeatureExtractor(self.logger)
        self.feature_extractor.add_extractor(glcm_extractor)
        self.feature_extractor.add_extractor(color_extractor)
        
        # Extract features - need to provide both grayscale and color images
        # Convert to grayscale for GLCM features
        gray_images = []
        for img in images:
            if len(img.shape) == 3:
                gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray_img = img
            gray_images.append(gray_img)
        gray_images = np.array(gray_images)
        
        # Prepare data structure for feature extractors
        preprocessed_data = {
            'glcm': gray_images,  # Grayscale images for GLCM
            'color': images       # Color images for color histogram
        }
        
        # Extract features
        features = self.feature_extractor.extract_features(preprocessed_data)
        
        self.logger.info(f"Extracted features shape: {features.shape}")
        self.logger.info(f"Feature info: {self.feature_extractor.get_combined_feature_info()}")
        
        return features
    
    def train_ethnic_classifier(self, features: np.ndarray, ethnic_labels: np.ndarray) -> Dict[str, Any]:
        """Train classifier for 9 ethnic groups."""
        self.logger.info("Training ethnic classifier...")
        
        # Encode ethnic labels
        ethnic_labels_encoded = self.ethnic_encoder.fit_transform(ethnic_labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, ethnic_labels_encoded, test_size=0.2, random_state=42, stratify=ethnic_labels_encoded
        )
        
        # Create and train model
        self.ethnic_model = ModelFactory.create_trainer('RandomForest', self.logger, self.progress)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = self.ethnic_model.cross_validate(X_train, y_train, 5)
        
        # Train final model
        self.ethnic_model.train(X_train, y_train)
        
        # Evaluate on test set
        y_pred = self.ethnic_model.trained_model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        # Get ethnic class names
        ethnic_class_names = self.ethnic_encoder.classes_
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=ethnic_class_names, output_dict=True)
        
        results = {
            'cv_scores': cv_scores,
            'test_accuracy': test_accuracy,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'class_names': ethnic_class_names.tolist(),
            'n_classes': len(ethnic_class_names)
        }
        
        self.logger.info(f"Ethnic classification - CV accuracy: {cv_scores['mean_accuracy']:.3f} ± {cv_scores['std_accuracy']:.3f}")
        self.logger.info(f"Ethnic classification - Test accuracy: {test_accuracy:.3f}")
        
        return results
    
    def train_region_classifier(self, features: np.ndarray, region_labels: np.ndarray) -> Dict[str, Any]:
        """Train classifier for 3 Indonesian regions."""
        self.logger.info("Training region classifier...")
        
        # Encode region labels
        region_labels_encoded = self.region_encoder.fit_transform(region_labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, region_labels_encoded, test_size=0.2, random_state=42, stratify=region_labels_encoded
        )
        
        # Create and train model
        self.region_model = ModelFactory.create_trainer('RandomForest', self.logger, self.progress)
        
        # Cross-validation
        cv_scores = self.region_model.cross_validate(X_train, y_train, 5)
        
        # Train final model
        self.region_model.train(X_train, y_train)
        
        # Evaluate on test set
        y_pred = self.region_model.trained_model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        # Get region class names
        region_class_names = self.region_encoder.classes_
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=region_class_names, output_dict=True)
        
        results = {
            'cv_scores': cv_scores,
            'test_accuracy': test_accuracy,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'class_names': region_class_names.tolist(),
            'n_classes': len(region_class_names)
        }
        
        self.logger.info(f"Region classification - CV accuracy: {cv_scores['mean_accuracy']:.3f} ± {cv_scores['std_accuracy']:.3f}")
        self.logger.info(f"Region classification - Test accuracy: {test_accuracy:.3f}")
        
        return results
    
    def test_hierarchical_pipeline(self, features: np.ndarray, ethnic_labels: np.ndarray) -> Dict[str, Any]:
        """Test hierarchical classification pipeline."""
        self.logger.info("Testing hierarchical classification pipeline...")
        
        # Split data
        ethnic_labels_encoded = self.ethnic_encoder.transform(ethnic_labels)
        region_labels = np.array([self.ethnic_to_region.get(self.ethnic_encoder.inverse_transform([label])[0], 'Unknown') for label in ethnic_labels_encoded])
        region_labels_encoded = self.region_encoder.transform(region_labels)
        
        X_train, X_test, y_ethnic_train, y_ethnic_test = train_test_split(
            features, ethnic_labels_encoded, test_size=0.2, random_state=42, stratify=ethnic_labels_encoded
        )
        
        _, _, y_region_train, y_region_test = train_test_split(
            features, region_labels_encoded, test_size=0.2, random_state=42, stratify=region_labels_encoded
        )
        
        # Method 1: Direct region prediction
        region_pred_direct = self.region_model.trained_model.predict(X_test)
        direct_accuracy = accuracy_score(y_region_test, region_pred_direct)
        
        # Method 2: Ethnic prediction -> Region mapping
        ethnic_pred = self.ethnic_model.trained_model.predict(X_test)
        ethnic_pred_names = self.ethnic_encoder.inverse_transform(ethnic_pred)
        region_pred_mapped = np.array([self.ethnic_to_region.get(ethnic, 'Unknown') for ethnic in ethnic_pred_names])
        region_pred_mapped_encoded = self.region_encoder.transform(region_pred_mapped)
        mapped_accuracy = accuracy_score(y_region_test, region_pred_mapped_encoded)
        
        # Method 3: Hybrid approach (use both predictions)
        # For now, just use direct prediction as it's simpler
        hybrid_accuracy = direct_accuracy
        
        results = {
            'direct_region_accuracy': direct_accuracy,
            'ethnic_to_region_mapped_accuracy': mapped_accuracy,
            'hybrid_accuracy': hybrid_accuracy,
            'test_samples': len(X_test)
        }
        
        self.logger.info(f"Hierarchical pipeline results:")
        self.logger.info(f"  Direct region prediction: {direct_accuracy:.3f}")
        self.logger.info(f"  Ethnic → Region mapping: {mapped_accuracy:.3f}")
        self.logger.info(f"  Hybrid approach: {hybrid_accuracy:.3f}")
        
        return results
    
    def create_visualizations(self, output_dir: str) -> None:
        """Create visualization plots."""
        self.logger.info("Creating visualizations...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Dataset distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Ethnic group distribution
        ethnic_counts = self.results['dataset_info']['ethnic_counts']
        ax1.bar(ethnic_counts.keys(), ethnic_counts.values())
        ax1.set_title('Ethnic Group Distribution')
        ax1.set_xlabel('Ethnic Group')
        ax1.set_ylabel('Number of Images')
        ax1.tick_params(axis='x', rotation=45)
        
        # Region distribution
        region_counts = self.results['dataset_info']['region_counts']
        ax2.bar(region_counts.keys(), region_counts.values())
        ax2.set_title('Indonesian Region Distribution')
        ax2.set_xlabel('Region')
        ax2.set_ylabel('Number of Images')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'dataset_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Confusion matrices
        if 'ethnic_classification' in self.results and 'confusion_matrix' in self.results['ethnic_classification']:
            cm = np.array(self.results['ethnic_classification']['confusion_matrix'])
            class_names = self.results['ethnic_classification']['class_names']
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names)
            plt.title('Ethnic Classification Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.xticks(rotation=45)
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'ethnic_confusion_matrix.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        if 'region_classification' in self.results and 'confusion_matrix' in self.results['region_classification']:
            cm = np.array(self.results['region_classification']['confusion_matrix'])
            class_names = self.results['region_classification']['class_names']
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                       xticklabels=class_names, yticklabels=class_names)
            plt.title('Region Classification Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'region_confusion_matrix.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        # Performance comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = ['CV Accuracy', 'Test Accuracy']
        ethnic_scores = [
            self.results['ethnic_classification']['cv_scores']['mean_accuracy'],
            self.results['ethnic_classification']['test_accuracy']
        ]
        region_scores = [
            self.results['region_classification']['cv_scores']['mean_accuracy'],
            self.results['region_classification']['test_accuracy']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax.bar(x - width/2, ethnic_scores, width, label='Ethnic Classification (9 classes)', alpha=0.8)
        ax.bar(x + width/2, region_scores, width, label='Region Classification (3 classes)', alpha=0.8)
        
        ax.set_ylabel('Accuracy')
        ax.set_title('Classification Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for i, (ethnic, region) in enumerate(zip(ethnic_scores, region_scores)):
            ax.text(i - width/2, ethnic + 0.01, f'{ethnic:.3f}', ha='center', va='bottom')
            ax.text(i + width/2, region + 0.01, f'{region:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Visualizations saved to: {output_dir}")
    
    def save_models(self, output_dir: str) -> None:
        """Save trained models."""
        self.logger.info("Saving trained models...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        model_saver = ModelSaver(self.logger)
        
        if self.ethnic_model:
            ethnic_model_path = os.path.join(output_dir, 'ethnic_classifier.pkl')
            model_saver.save_model(self.ethnic_model.get_estimator(), ethnic_model_path)
            
            # Save ethnic encoder
            import pickle
            with open(os.path.join(output_dir, 'ethnic_encoder.pkl'), 'wb') as f:
                pickle.dump(self.ethnic_encoder, f)
        
        if self.region_model:
            region_model_path = os.path.join(output_dir, 'region_classifier.pkl')
            model_saver.save_model(self.region_model.get_estimator(), region_model_path)
            
            # Save region encoder
            import pickle
            with open(os.path.join(output_dir, 'region_encoder.pkl'), 'wb') as f:
                pickle.dump(self.region_encoder, f)
        
        # Save feature extractor info
        if self.feature_extractor:
            feature_info = self.feature_extractor.get_combined_feature_info()
            with open(os.path.join(output_dir, 'feature_info.json'), 'w') as f:
                json.dump(feature_info, f, indent=2)
        
        # Save ethnic to region mapping
        with open(os.path.join(output_dir, 'ethnic_to_region_mapping.json'), 'w') as f:
            json.dump(self.ethnic_to_region, f, indent=2)
        
        self.logger.info(f"Models and metadata saved to: {output_dir}")
    
    def run_full_pipeline(self, data_path: str, output_dir: str, sample_size: int = None) -> Dict[str, Any]:
        """Run the complete hierarchical classification pipeline."""
        self.logger.info("Starting hierarchical ethnic classification pipeline...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load and prepare data
        data = self.load_and_prepare_data(data_path, sample_size)
        
        # Extract features
        features = self.extract_features(data['images'])
        
        # Train ethnic classifier
        self.results['ethnic_classification'] = self.train_ethnic_classifier(
            features, data['ethnic_labels']
        )
        
        # Train region classifier
        self.results['region_classification'] = self.train_region_classifier(
            features, data['region_labels']
        )
        
        # Test hierarchical pipeline
        self.results['hierarchical_pipeline'] = self.test_hierarchical_pipeline(
            features, data['ethnic_labels']
        )
        
        # Create visualizations
        self.create_visualizations(output_dir)
        
        # Save models
        self.save_models(output_dir)
        
        # Save results
        results_file = os.path.join(output_dir, 'hierarchical_classification_results.json')
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        self.logger.info(f"Pipeline completed! Results saved to: {output_dir}")
        
        return self.results


def main():
    parser = argparse.ArgumentParser(description='Hierarchical ethnic classification test')
    parser.add_argument('--dataset-path', default='dataset/dataset_periorbitalv2',
                       help='Path to the periorbital v2 dataset')
    parser.add_argument('--output-dir', default='logs/hierarchical_classification',
                       help='Output directory for results')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Sample size for faster testing (default: use all data)')
    
    args = parser.parse_args()
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    
    # Setup logging
    import logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = TrainingLogger('hierarchical_classifier', console_level=log_level)
    progress = ProgressTracker(logger)
    
    print("=" * 80)
    print("HIERARCHICAL ETHNIC CLASSIFICATION")
    print("=" * 80)
    print(f"Dataset path: {args.dataset_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    print("Ethnic to Region Mapping:")
    print("  Indonesia Barat (West): Batak, Sundanese, Javanese")
    print("  Indonesia Tengah (Central): Bali, Banjar, Malay")
    print("  Indonesia Timur (East): Bugis, Ambon, Papua")
    print("=" * 80)
    
    try:
        # Create classifier
        classifier = HierarchicalEthnicClassifier(logger, progress)
        
        # Run pipeline
        results = classifier.run_full_pipeline(args.dataset_path, output_dir, args.sample_size)
        
        # Print summary
        print("\n" + "=" * 80)
        print("FINAL RESULTS SUMMARY")
        print("=" * 80)
        print(f"Dataset: {results['dataset_info']['total_samples']} samples, {len(results['dataset_info']['ethnic_groups'])} ethnic groups")
        print(f"Ethnic Classification Accuracy: {results['ethnic_classification']['test_accuracy']:.3f}")
        print(f"Region Classification Accuracy: {results['region_classification']['test_accuracy']:.3f}")
        print(f"Hierarchical Pipeline - Direct: {results['hierarchical_pipeline']['direct_region_accuracy']:.3f}")
        print(f"Hierarchical Pipeline - Mapped: {results['hierarchical_pipeline']['ethnic_to_region_mapped_accuracy']:.3f}")
        print("=" * 80)
        print(f"Results saved to: {output_dir}")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
