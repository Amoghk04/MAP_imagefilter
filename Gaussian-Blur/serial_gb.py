# Serial Gaussian Blur
import cv2
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image

def serial_gaussian_blur(image_path, sigma):
    """Serial implementation matching scalability_test.py"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    blurred_image = gaussian_filter(image_np, sigma=sigma)
    return image_np, blurred_image

def display_images(original, blurred):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title('Blurred Image')
    plt.imshow(blurred, cmap='gray')
    plt.axis('off')

    plt.show()

def test_multiple_sigmas():
    """Test serial implementation with multiple sigma values like scalability_test.py"""
    image_path = '../images/lenna.png'
    sigmas = [1, 3, 5, 10, 15, 20, 30]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print("=== Serial Gaussian Blur - Multiple Sigma Test ===")
    print(f"Image: {image_path}")
    print(f"Testing sigma values: {sigmas}")
    
    # Get image info
    with Image.open(image_path) as img:
        w, h = img.size
        print(f"Image size: {w}x{h} = {w*h:,} pixels")
    
    results = []
    
    for sigma in sigmas:
        print(f"\n--- Testing σ={sigma} ---")
        
        start_time = time.time()
        original_image, blurred_image = serial_gaussian_blur(image_path, sigma)
        end_time = time.time()
        
        processing_time = end_time - start_time
        results.append({
            'sigma': sigma,
            'time': processing_time,
            'original': original_image,
            'blurred': blurred_image
        })
        
        print(f"Serial processing time: {processing_time:.4f} seconds")
        
        # Save individual images
        save_result_images(original_image, blurred_image, sigma, processing_time)
    
    # Create comprehensive analysis
    create_sigma_analysis(results)
    
    return results

def save_result_images(original, blurred, sigma, timing):
    """Save result images for each sigma"""
    output_dir = "serial_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/original.png")
    Image.fromarray(blurred).save(f"{output_dir}/serial_sigma_{sigma}.png")
    
    # Save comparison
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title(f'Serial Gaussian Blur (σ={sigma})\nTime: {timing:.4f}s')
    plt.imshow(blurred, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/serial_comparison_sigma_{sigma}.png', dpi=150, bbox_inches='tight')
    plt.close()

def create_sigma_analysis(results):
    """Create analysis across different sigma values"""
    sigmas = [r['sigma'] for r in results]
    times = [r['time'] for r in results]
    
    # Create performance plot
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Processing time vs sigma
    plt.subplot(2, 2, 1)
    plt.plot(sigmas, times, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Sigma Values')
    plt.ylabel('Time (seconds)')
    plt.title('Serial Processing Time vs Sigma')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Show some blur examples
    selected_indices = [0, len(results)//2, -1]  # First, middle, last
    for i, idx in enumerate(selected_indices):
        plt.subplot(2, 3, 4 + i)
        result = results[idx]
        plt.imshow(result['blurred'], cmap='gray')
        plt.title(f'σ={result["sigma"]} ({result["time"]:.3f}s)')
        plt.axis('off')
    
    plt.tight_layout()
    output_dir = "serial_results"
    plt.savefig(f'{output_dir}/serial_performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Serial Performance Summary ===")
    avg_time = np.mean(times)
    print(f"Average processing time: {avg_time:.4f}s")
    print(f"Fastest (σ={sigmas[np.argmin(times)]}): {min(times):.4f}s")
    print(f"Slowest (σ={sigmas[np.argmax(times)]}): {max(times):.4f}s")
    print(f"Performance analysis saved in '{output_dir}/' folder")
    print(f"Individual results saved in '{output_dir}/' directory")

def main():
    """Main function for single sigma test (backward compatibility)"""
    image_path = '../images/lenna.png'
    sigma = 5
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    print(f"Gaussian blur sigma: {sigma}")
    
    start_time = time.time()
    original_image, blurred_image = serial_gaussian_blur(image_path, sigma)
    end_time = time.time()

    print(f"Time taken for Gaussian Blur: {end_time - start_time:.4f} seconds")

    # Display results
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original_image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f'Gaussian Blurred Image (σ={sigma})')
    plt.imshow(blurred_image, cmap='gray')
    plt.axis('off')

    # Save the comparison image
    plt.tight_layout()
    plt.savefig('gaussian_blur_comparison.png', dpi=150, bbox_inches='tight')
    print("Comparison saved as 'gaussian_blur_comparison.png'")
    
    # Also save individual images
    plt.figure(figsize=(8, 6))
    plt.imshow(original_image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    plt.savefig('original_image.png', dpi=150, bbox_inches='tight')
    
    plt.figure(figsize=(8, 6))
    plt.imshow(blurred_image, cmap='gray')
    plt.title(f'Gaussian Blurred Image (σ={sigma})')
    plt.axis('off')
    plt.savefig('blurred_image.png', dpi=150, bbox_inches='tight')
    
    print("Individual images saved as 'original_image.png' and 'blurred_image.png'")
    
    plt.show()

if __name__ == "__main__":
    try:
        # Test multiple sigma values (matching scalability_test.py approach)
        test_multiple_sigmas()
        
        print("\n" + "="*50)
        print("For single sigma test, call main() function")
        print("="*50)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()