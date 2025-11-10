# Serial Laplacian Filter
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image

def laplacian_naive(image: np.ndarray, diagonal: bool = False, mode: str = "reflect") -> np.ndarray:
    """Compute Laplacian using explicit Python loops (baseline serial implementation)."""
    padded = np.pad(image, 1, mode=mode)
    h, w = image.shape
    lap = np.empty((h, w), dtype=np.float64)
    for i in range(h):
        pi = i + 1
        for j in range(w):
            pj = j + 1
            center = padded[pi, pj]
            value = -4.0 * center
            value += padded[pi - 1, pj] + padded[pi + 1, pj]  # vertical neighbours
            value += padded[pi, pj - 1] + padded[pi, pj + 1]  # horizontal neighbours
            if diagonal:
                value += padded[pi - 1, pj - 1] + padded[pi - 1, pj + 1]
                value += padded[pi + 1, pj - 1] + padded[pi + 1, pj + 1]
                value -= 4.0 * center  # adjust for -8 total weight
            lap[i, j] = value
    return lap

def normalize_laplacian(lap: np.ndarray, percentiles=(1.0, 99.0)) -> np.ndarray:
    """Normalize Laplacian magnitude for visualization with contrast stretching.

    Uses absolute value then stretches between given percentiles to avoid
    all‑dark output when most values are near zero.
    """
    mag = np.abs(lap)
    lo, hi = np.percentile(mag, percentiles)
    if hi <= lo:  # fallback
        hi = mag.max()
        lo = mag.min()
    if hi == lo:
        return np.zeros_like(mag, dtype=np.uint8)
    scaled = np.clip((mag - lo) / (hi - lo), 0, 1)
    # Optional slight gamma to boost mid‑tones
    gamma = 0.8
    scaled = scaled ** gamma
    return (scaled * 255).astype(np.uint8)

def serial_laplacian_filter(image_path, diagonal: bool = False, enhance: bool = True):
    """Serial Laplacian filter using naive loops (baseline for comparison).

    Parameters
    ----------
    image_path : str
        Path to input image.
    diagonal : bool
        Use 8-neighbour Laplacian if True.
    enhance : bool
        Apply percentile-based contrast enhancement to normalized output.
    """
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    lap_raw = laplacian_naive(image_np, diagonal=diagonal, mode="reflect")
    if enhance:
        lap_norm = normalize_laplacian(lap_raw)
    else:
        mag = np.abs(lap_raw)
        lap_norm = (mag / (mag.max() if mag.max() else 1) * 255).astype(np.uint8)
    return image_np.astype(np.uint8), lap_raw, lap_norm

def display_images(original, laplacian, laplacian_normalized):
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('Laplacian Filter (Raw)')
    plt.imshow(laplacian, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title('Laplacian Filter (Normalized)')
    plt.imshow(laplacian_normalized, cmap='gray')
    plt.axis('off')

    plt.show()

def test_multiple_images():
    """Test serial implementation with multiple images"""
    image_paths = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana')
    ]
    
    # Filter existing images
    valid_images = []
    for path, name in image_paths:
        if os.path.exists(path):
            valid_images.append((path, name))
        else:
            print(f"Warning: Image not found at {path}")
    
    if not valid_images:
        print("Error: No valid images found")
        return
    
    print("=== Serial Laplacian Filter - Multiple Image Test ===")
    print(f"Testing {len(valid_images)} images")
    
    results = []
    
    for image_path, image_name in valid_images:
        print(f"\n--- Testing {image_name} ---")
        print(f"Image path: {image_path}")
        
        # Get image info
        with Image.open(image_path) as img:
            w, h = img.size
            print(f"Image size: {w}x{h} = {w*h:,} pixels")
        
        start_time = time.time()
        original_image, laplacian_image, laplacian_normalized = serial_laplacian_filter(image_path)
        end_time = time.time()
        
        processing_time = end_time - start_time
        results.append({
            'name': image_name,
            'time': processing_time,
            'original': original_image,
            'laplacian': laplacian_image,
            'laplacian_normalized': laplacian_normalized,
            'size': (w, h)
        })
        
        print(f"Serial processing time: {processing_time:.4f} seconds")
        
        # Save individual images
        save_result_images(original_image, laplacian_image, laplacian_normalized, 
                          image_name, processing_time)
    
    # Create comprehensive analysis
    create_image_analysis(results)
    
    return results

def save_result_images(original, laplacian, laplacian_normalized, image_name, timing):
    """Save result images for each test"""
    output_dir = "serial_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/{image_name}_original.png")
    Image.fromarray(laplacian_normalized).save(f"{output_dir}/{image_name}_serial_laplacian.png")
    
    # Save comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title(f'Laplacian (Raw)\nTime: {timing:.4f}s')
    # Symmetric scaling around zero helps reveal edges clearly
    vmax = np.max(np.abs(laplacian)) + 1e-9
    plt.imshow(laplacian, cmap='gray', vmin=-vmax, vmax=vmax)
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title('Laplacian (Normalized)')
    plt.imshow(laplacian_normalized, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/serial_{image_name}_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

def create_image_analysis(results):
    """Create analysis across different images"""
    names = [r['name'] for r in results]
    times = [r['time'] for r in results]
    sizes = [r['size'][0] * r['size'][1] for r in results]
    
    # Create performance plot
    plt.figure(figsize=(16, 10))
    
    # Plot 1: Processing time comparison
    plt.subplot(2, 3, 1)
    bars = plt.bar(names, times, color='steelblue', alpha=0.7)
    plt.ylabel('Time (seconds)')
    plt.title('Serial Processing Time by Image')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, time in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.4f}s', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Processing time vs image size
    plt.subplot(2, 3, 2)
    plt.scatter([s/1e6 for s in sizes], times, s=200, c='steelblue', alpha=0.6, edgecolors='black', linewidth=2)
    for i, name in enumerate(names):
        plt.annotate(name, (sizes[i]/1e6, times[i]), xytext=(5, 5), 
                    textcoords='offset points', fontsize=9)
    plt.xlabel('Image Size (Megapixels)')
    plt.ylabel('Time (seconds)')
    plt.title('Time vs Image Size')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Efficiency (pixels per second)
    plt.subplot(2, 3, 3)
    efficiency = [sizes[i]/times[i]/1e6 for i in range(len(results))]
    bars = plt.bar(names, efficiency, color='green', alpha=0.7)
    plt.ylabel('Megapixels/second')
    plt.title('Processing Efficiency')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, eff in zip(bars, efficiency):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{eff:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4-6: Show Laplacian results
    for i, result in enumerate(results):
        plt.subplot(2, 3, 4 + i)
        plt.imshow(result['laplacian_normalized'], cmap='gray')
        plt.title(f'{result["name"]}\n{result["time"]:.4f}s')
        plt.axis('off')
    
    plt.tight_layout()
    output_dir = "serial_results"
    plt.savefig(f'{output_dir}/serial_performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Serial Performance Summary ===")
    avg_time = np.mean(times)
    avg_efficiency = np.mean(efficiency)
    print(f"Average processing time: {avg_time:.4f}s")
    print(f"Average efficiency: {avg_efficiency:.2f} Megapixels/second")
    print(f"Fastest: {names[np.argmin(times)]} - {min(times):.4f}s")
    print(f"Slowest: {names[np.argmax(times)]} - {max(times):.4f}s")
    print(f"Performance analysis saved in '{output_dir}/' folder")
    print(f"Individual results saved in '{output_dir}/' directory")

def main():
    """Main function for single image test"""
    image_path = '../images/lenna.png'
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    
    start_time = time.time()
    original_image, laplacian_image, laplacian_normalized = serial_laplacian_filter(image_path)
    end_time = time.time()

    print(f"Time taken for Laplacian Filter: {end_time - start_time:.4f} seconds")

    # Display results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title('Original Image')
    plt.imshow(original_image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('Laplacian Filter (Raw)')
    plt.imshow(laplacian_image, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title('Laplacian Filter (Normalized)')
    plt.imshow(laplacian_normalized, cmap='gray')
    plt.axis('off')

    # Save the comparison image
    plt.tight_layout()
    plt.savefig('laplacian_filter_comparison.png', dpi=150, bbox_inches='tight')
    print("Comparison saved as 'laplacian_filter_comparison.png'")
    
    plt.show()

if __name__ == "__main__":
    try:
        # Test multiple images
        test_multiple_images()
        
        print("\n" + "="*50)
        print("For single image test, call main() function")
        print("="*50)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()
