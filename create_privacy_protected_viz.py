#!/usr/bin/env python3
"""
Privacy-Protected Periorbital Dataset Visualization
Creates blurred face images while keeping periorbital regions clear
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import random
from PIL import Image, ImageFilter

# Set publication-quality style
plt.rcParams.update({
    'font.size': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

def blur_face_region(image, blur_strength=15):
    """Blur the face region while keeping periorbital area relatively clear"""
    blurred = image.copy()
    
    # Ensure blur_strength is odd and positive
    if blur_strength % 2 == 0:
        blur_strength += 1
    if blur_strength < 1:
        blur_strength = 1
    
    # Apply Gaussian blur to the entire image
    blurred = cv2.GaussianBlur(blurred, (blur_strength, blur_strength), 0)
    
    # Create a mask for the periorbital region (eye area)
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Define periorbital region (eye area)
    eye_region_h = int(h * 0.3)
    eye_region_w = int(w * 0.6)
    start_y = int(h * 0.2)
    start_x = int(w * 0.2)
    
    # Create elliptical mask for periorbital region
    cv2.ellipse(mask, (start_x + eye_region_w//2, start_y + eye_region_h//2), 
                (eye_region_w//2, eye_region_h//2), 0, 0, 360, 255, -1)
    
    # Apply feathering to the mask edges
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    mask = mask.astype(np.float32) / 255.0
    
    # Blend original and blurred images
    if len(image.shape) == 3:
        mask = np.stack([mask] * 3, axis=2)
    
    result = (image.astype(np.float32) * mask + blurred.astype(np.float32) * (1 - mask)).astype(np.uint8)
    
    return result

def load_matching_samples(holistik_path, periorbital_path, ethnicities, num_samples=1):
    """Load matching samples from both datasets"""
    samples = {}
    
    for ethnicity in ethnicities:
        holistik_ethnicity_path = Path(holistik_path) / ethnicity
        periorbital_ethnicity_path = Path(periorbital_path) / ethnicity
        
        if holistik_ethnicity_path.exists() and periorbital_ethnicity_path.exists():
            # Get image files from both directories
            holistik_files = []
            periorbital_files = []
            
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                holistik_files.extend(holistik_ethnicity_path.glob(ext))
                periorbital_files.extend(periorbital_ethnicity_path.glob(ext))
            
            if holistik_files and periorbital_files:
                # Try to find matching files (same filename)
                matching_pairs = []
                
                for holistik_file in holistik_files:
                    # Look for corresponding periorbital file
                    periorbital_file = periorbital_ethnicity_path / holistik_file.name
                    if periorbital_file.exists():
                        matching_pairs.append((holistik_file, periorbital_file))
                
                if matching_pairs:
                    # Randomly select samples
                    selected_pairs = random.sample(matching_pairs, min(num_samples, len(matching_pairs)))
                    samples[ethnicity] = selected_pairs
                else:
                    # If no exact matches, just take random samples from each
                    selected_holistik = random.sample(holistik_files, min(num_samples, len(holistik_files)))
                    selected_periorbital = random.sample(periorbital_files, min(num_samples, len(periorbital_files)))
                    samples[ethnicity] = list(zip(selected_holistik, selected_periorbital))
    
    return samples

def create_privacy_protected_comparison():
    """Create privacy-protected before/after periorbital extraction visualization"""
    holistik_path = "D:/Projects/game-issat/etnis-id/dataset/dataset_holistik"
    periorbital_path = "D:/Projects/game-issat/etnis-id/dataset/dataset_periorbital"
    ethnicities = ['Banjar', 'Bugis', 'Javanese', 'Malay', 'Sundanese']
    
    # Load matching samples
    samples = load_matching_samples(holistik_path, periorbital_path, ethnicities, num_samples=1)
    
    if not samples:
        print("No matching samples found. Creating demo visualization...")
        create_demo_privacy_comparison()
        return
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), dpi=300)
    fig.suptitle('Periorbital Region Extraction: Before vs After\n(Privacy-Protected: Blurred Face Images → Clear Periorbital Regions)', 
                 fontsize=16, fontweight='bold')
    
    for i, ethnicity in enumerate(ethnicities):
        if ethnicity in samples and samples[ethnicity]:
            holistik_path, periorbital_path = samples[ethnicity][0]
            
            try:
                # Load original image
                original = cv2.imread(str(holistik_path))
                if original is not None:
                    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                    
                    # Apply privacy protection (blur face, keep periorbital region clear)
                    privacy_protected = blur_face_region(original_rgb, blur_strength=21)
                    
                    # Load periorbital image
                    periorbital = cv2.imread(str(periorbital_path))
                    if periorbital is not None:
                        periorbital_rgb = cv2.cvtColor(periorbital, cv2.COLOR_BGR2RGB)
                        
                        # Plot privacy-protected original
                        axes[0, i].imshow(privacy_protected)
                        axes[0, i].set_title(f'{ethnicity}\n(Privacy-Protected)', fontweight='bold')
                        axes[0, i].axis('off')
                        
                        # Add bounding box to show periorbital region
                        h, w = privacy_protected.shape[:2]
                        eye_region_h = int(h * 0.3)
                        eye_region_w = int(w * 0.6)
                        start_y = int(h * 0.2)
                        start_x = int(w * 0.2)
                        
                        rect = patches.Rectangle((start_x, start_y), eye_region_w, eye_region_h, 
                                               linewidth=3, edgecolor='red', facecolor='none')
                        axes[0, i].add_patch(rect)
                        
                        # Add "CLEAR" label in the periorbital region
                        axes[0, i].text(start_x + eye_region_w//2, start_y + eye_region_h//2, 
                                       'CLEAR', ha='center', va='center', 
                                       fontsize=10, fontweight='bold', 
                                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
                        
                        # Plot periorbital region
                        axes[1, i].imshow(periorbital_rgb)
                        axes[1, i].set_title(f'{ethnicity}\n(Periorbital)', fontweight='bold')
                        axes[1, i].axis('off')
                    else:
                        axes[0, i].text(0.5, 0.5, f'{ethnicity}\n(Periorbital\nLoad Error)', 
                                       ha='center', va='center', transform=axes[0, i].transAxes)
                        axes[0, i].axis('off')
                        axes[1, i].axis('off')
                else:
                    axes[0, i].text(0.5, 0.5, f'{ethnicity}\n(Original\nLoad Error)', 
                                   ha='center', va='center', transform=axes[0, i].transAxes)
                    axes[0, i].axis('off')
                    axes[1, i].axis('off')
            except Exception as e:
                print(f"Error processing {ethnicity}: {e}")
                axes[0, i].text(0.5, 0.5, f'{ethnicity}\n(Error)', 
                               ha='center', va='center', transform=axes[0, i].transAxes)
                axes[0, i].axis('off')
                axes[1, i].axis('off')
        else:
            axes[0, i].text(0.5, 0.5, f'{ethnicity}\n(No Data)', 
                           ha='center', va='center', transform=axes[0, i].transAxes)
            axes[0, i].axis('off')
            axes[1, i].axis('off')
    
    # Add labels
    axes[0, 0].text(-0.1, 0.5, 'Privacy-Protected\nFace Images\n(Blurred)', rotation=90, 
                   ha='center', va='center', transform=axes[0, 0].transAxes, 
                   fontsize=12, fontweight='bold')
    axes[1, 0].text(-0.1, 0.5, 'Periorbital\nRegions\n(Clear)', rotation=90, 
                   ha='center', va='center', transform=axes[1, 0].transAxes, 
                   fontsize=12, fontweight='bold')
    
    # Add privacy notice
    fig.text(0.5, 0.02, 'Privacy Notice: Face images are blurred to protect identity while preserving periorbital region clarity for research demonstration', 
             ha='center', fontsize=10, style='italic', color='gray')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)
    
    # Save plot
    output_dir = Path("paper_visualizations")
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'privacy_protected_periorbital.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_dir / 'privacy_protected_periorbital.png'}")

def create_demo_privacy_comparison():
    """Create demo privacy-protected visualization when no real data is available"""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), dpi=300)
    fig.suptitle('Periorbital Region Extraction: Before vs After\n(Demo - Privacy-Protected)', 
                 fontsize=16, fontweight='bold')
    
    ethnicities = ['Banjar', 'Bugis', 'Javanese', 'Malay', 'Sundanese']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for i, (ethnicity, color) in enumerate(zip(ethnicities, colors)):
        # Create demo original face
        demo_face = np.random.randint(100, 200, (300, 300, 3), dtype=np.uint8)
        demo_face[:, :] = [int(c*255) for c in plt.cm.Set3(i/5)[:3]]
        
        # Add some face-like features
        cv2.circle(demo_face, (120, 100), 20, (0, 0, 0), -1)  # Left eye
        cv2.circle(demo_face, (180, 100), 20, (0, 0, 0), -1)  # Right eye
        cv2.ellipse(demo_face, (150, 150), (30, 15), 0, 0, 180, (0, 0, 0), 2)  # Nose
        cv2.ellipse(demo_face, (150, 180), (40, 20), 0, 0, 180, (0, 0, 0), 2)  # Mouth
        
        # Apply privacy protection (blur) - ensure odd kernel size
        privacy_protected = cv2.GaussianBlur(demo_face, (25, 25), 0)
        
        # Create clear periorbital region in the blurred image
        eye_region = demo_face[80:140, 80:220]  # Extract clear eye region
        privacy_protected[80:140, 80:220] = eye_region  # Replace blurred region with clear
        
        # Plot privacy-protected original
        axes[0, i].imshow(privacy_protected)
        axes[0, i].set_title(f'{ethnicity}\n(Privacy-Protected)', fontweight='bold')
        axes[0, i].axis('off')
        
        # Add bounding box
        rect = patches.Rectangle((80, 80), 140, 60, linewidth=3, edgecolor='red', facecolor='none')
        axes[0, i].add_patch(rect)
        
        # Add "CLEAR" label
        axes[0, i].text(150, 110, 'CLEAR', ha='center', va='center', 
                       fontsize=10, fontweight='bold', 
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
        
        # Create demo periorbital region
        periorbital = demo_face[80:140, 80:220]  # Extract eye region
        periorbital_resized = cv2.resize(periorbital, (256, 256))
        
        axes[1, i].imshow(periorbital_resized)
        axes[1, i].set_title(f'{ethnicity}\n(Periorbital)', fontweight='bold')
        axes[1, i].axis('off')
    
    # Add labels
    axes[0, 0].text(-0.1, 0.5, 'Privacy-Protected\nFace Images\n(Blurred)', rotation=90, 
                   ha='center', va='center', transform=axes[0, 0].transAxes, 
                   fontsize=12, fontweight='bold')
    axes[1, 0].text(-0.1, 0.5, 'Periorbital\nRegions\n(Clear)', rotation=90, 
                   ha='center', va='center', transform=axes[1, 0].transAxes, 
                   fontsize=12, fontweight='bold')
    
    # Add privacy notice
    fig.text(0.5, 0.02, 'Privacy Notice: Face images are blurred to protect identity while preserving periorbital region clarity for research demonstration', 
             ha='center', fontsize=10, style='italic', color='gray')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)
    
    # Save plot
    output_dir = Path("paper_visualizations")
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'demo_privacy_protected_periorbital.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_dir / 'demo_privacy_protected_periorbital.png'}")

if __name__ == "__main__":
    print("🔒 Creating Privacy-Protected Periorbital Visualizations...")
    
    # Create privacy-protected visualization
    create_privacy_protected_comparison()
    
    print("\n🔒 PRIVACY PROTECTION FEATURES:")
    print("="*50)
    print("👤 Face images are blurred to protect identity")
    print("👁️ Periorbital regions remain clear for demonstration")
    print("🎯 Red bounding boxes show extraction regions")
    print("📝 Clear labels indicate privacy protection")
    print("🔬 Suitable for academic publication")
    print("="*50)
