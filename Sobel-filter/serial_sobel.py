# Serial Sobel Filter - Edge Detection
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image

def sobel_naive(image: np.ndarray, mode: str = "reflect") -> tuple:
    """Compute Sobel edge detection using explicit Python loops (baseline serial).
    
    Parameters
    ----------
    image : np.ndarray (H, W)
        Grayscale image as float array.
    mode : str
        Padding mode for borders.
    
    Returns
    -------
    magnitude : np.ndarray (H, W) float64
        Sobel gradient magnitude.
    direction : np.ndarray (H, W) float64
        Gradient direction in radians.
    """
    # Sobel kernels for horizontal (Gx) and vertical (Gy) gradients
    # Gx detects vertical edges, Gy detects horizontal edges
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float64)
    
    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]], dtype=np.float64)
    
    padded = np.pad(image, 1, mode=mode)
    h, w = image.shape
    gx = np.empty((h, w), dtype=np.float64)
    gy = np.empty((h, w), dtype=np.float64)
    
    # Apply convolution with nested loops
    for i in range(h):
        for j in range(w):
            # Extract 3x3 region
            region = padded[i:i+3, j:j+3]
            # Compute gradients
            gx[i, j] = np.sum(region * sobel_x)
            gy[i, j] = np.sum(region * sobel_y)
    
    # Calculate magnitude and direction
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx)
    
    return magnitude, direction, gx, gy

def normalize_sobel(magnitude: np.ndarray, percentiles=(1.0, 99.0), gamma=0.8) -> np.ndarray:
    """Normalize Sobel magnitude for visualization with contrast stretching.
    
    Parameters
    ----------
    magnitude : np.ndarray
        Raw Sobel magnitude values.
    percentiles : tuple(float, float)
        Low/high percentiles for robust min/max.
    gamma : float
        Gamma correction (<1 to boost mid tones).
    """
    lo, hi = np.percentile(magnitude, percentiles)
    if hi <= lo:
        lo, hi = magnitude.min(), magnitude.max()
    if hi == lo:
        return np.zeros_like(magnitude, dtype=np.uint8)
    scaled = np.clip((magnitude - lo) / (hi - lo), 0, 1)
    if abs(gamma - 1.0) > 1e-9:
        scaled = scaled ** gamma
    return (scaled * 255).astype(np.uint8)

def serial_sobel_filter(image_path: str, enhance: bool = True):
    """Serial Sobel filter using naive loops (baseline for comparison).
    
    Parameters
    ----------
    image_path : str
        Path to input image.
    enhance : bool
        Apply percentile-based contrast enhancement to normalized output.
    """
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    
    magnitude, direction, gx, gy = sobel_naive(image_np, mode="reflect")
    
    if enhance:
        magnitude_norm = normalize_sobel(magnitude)
    else:
        mag_max = magnitude.max() if magnitude.max() > 0 else 1
        magnitude_norm = (magnitude / mag_max * 255).astype(np.uint8)
    
    return image_np.astype(np.uint8), magnitude, magnitude_norm, direction, gx, gy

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
    
    print("=== Serial Sobel Filter - Multiple Image Test ===")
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
        original, magnitude, magnitude_norm, direction, gx, gy = serial_sobel_filter(image_path)
        end_time = time.time()
        
        processing_time = end_time - start_time
        results.append({
            'name': image_name,
            'time': processing_time,
            'original': original,
            'magnitude': magnitude,
            'magnitude_norm': magnitude_norm,
            'direction': direction,
            'gx': gx,
            'gy': gy,
            'size': (w, h)
        })
        
        print(f"Serial processing time: {processing_time:.4f} seconds")
        
        # Save individual images
        save_result_images(original, magnitude, magnitude_norm, direction, gx, gy,
                          image_name, processing_time)
    
    # Create comprehensive analysis
    create_image_analysis(results)
    
    return results

def save_result_images(original, magnitude, magnitude_norm, direction, gx, gy, 
                       image_name, timing):
    """Save result images for each test"""
    output_dir = "serial_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/{image_name}_original.png")
    Image.fromarray(magnitude_norm).save(f"{output_dir}/{image_name}_serial_sobel.png")
    
    # Save comprehensive comparison
    fig = plt.figure(figsize=(18, 10))
    
    # Original
    plt.subplot(2, 3, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    # Gradient X
    plt.subplot(2, 3, 2)
    plt.title('Gradient X (Gx)')
    vmax_x = np.max(np.abs(gx)) + 1e-9
    plt.imshow(gx, cmap='gray', vmin=-vmax_x, vmax=vmax_x)
    plt.axis('off')
    
    # Gradient Y
    plt.subplot(2, 3, 3)
    plt.title('Gradient Y (Gy)')
    vmax_y = np.max(np.abs(gy)) + 1e-9
    plt.imshow(gy, cmap='gray', vmin=-vmax_y, vmax=vmax_y)
    plt.axis('off')
    
    # Magnitude (raw)
    plt.subplot(2, 3, 4)
    plt.title(f'Magnitude (Raw)\nTime: {timing:.4f}s')
    plt.imshow(magnitude, cmap='hot')
    plt.colorbar()
    plt.axis('off')
    
    # Magnitude (normalized)
    plt.subplot(2, 3, 5)
    plt.title('Magnitude (Normalized)')
    plt.imshow(magnitude_norm, cmap='gray')
    plt.axis('off')
    
    # Direction
    plt.subplot(2, 3, 6)
    plt.title('Gradient Direction')
    plt.imshow(direction, cmap='hsv')
    plt.colorbar(label='Radians')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/serial_{image_name}_comprehensive.png', 
                dpi=150, bbox_inches='tight')
    plt.close()

def create_image_analysis(results):
    """Create analysis across different images"""
    names = [r['name'] for r in results]
    times = [r['time'] for r in results]
    sizes = [r['size'][0] * r['size'][1] for r in results]
    
    # Create performance plot
    fig = plt.figure(figsize=(20, 12))
    
    # Plot 1: Processing time comparison
    plt.subplot(3, 4, 1)
    bars = plt.bar(names, times, color='steelblue', alpha=0.7)
    plt.ylabel('Time (seconds)')
    plt.title('Serial Processing Time by Image')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, time in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.3f}s', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Processing time vs image size
    plt.subplot(3, 4, 2)
    plt.scatter([s/1e6 for s in sizes], times, s=200, c='steelblue', 
                alpha=0.6, edgecolors='black', linewidth=2)
    for i, name in enumerate(names):
        plt.annotate(name, (sizes[i]/1e6, times[i]), xytext=(5, 5), 
                    textcoords='offset points', fontsize=9)
    plt.xlabel('Image Size (Megapixels)')
    plt.ylabel('Time (seconds)')
    plt.title('Time vs Image Size')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Efficiency
    plt.subplot(3, 4, 3)
    efficiency = [sizes[i]/times[i]/1e6 for i in range(len(results))]
    bars = plt.bar(names, efficiency, color='green', alpha=0.7)
    plt.ylabel('Megapixels/second')
    plt.title('Processing Efficiency')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, eff in zip(bars, efficiency):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{eff:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Summary stats
    plt.subplot(3, 4, 4)
    plt.axis('off')
    summary_text = f"""
    Serial Sobel Summary
    
    Images Processed: {len(results)}
    Avg Time: {np.mean(times):.3f}s
    Total Time: {sum(times):.3f}s
    Avg Efficiency: {np.mean(efficiency):.2f} MP/s
    
    Fastest: {names[np.argmin(times)]}
    Time: {min(times):.3f}s
    
    Slowest: {names[np.argmax(times)]}
    Time: {max(times):.3f}s
    """
    plt.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plots 5-10: Show Sobel results for each image (2 rows)
    for i, result in enumerate(results):
        # Normalized magnitude
        row = 1 + (i // 3)
        col = 1 + (i % 3)
        plt.subplot(3, 4, row * 4 + col)
        plt.imshow(result['magnitude_norm'], cmap='gray')
        plt.title(f'{result["name"]}\n{result["time"]:.3f}s')
        plt.axis('off')
    
    plt.suptitle('Serial Sobel Filter - Performance Analysis', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_dir = "serial_results"
    plt.savefig(f'{output_dir}/serial_performance_analysis.png', 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Serial Performance Summary ===")
    avg_time = np.mean(times)
    avg_efficiency = np.mean(efficiency)
    print(f"Average processing time: {avg_time:.4f}s")
    print(f"Average efficiency: {avg_efficiency:.2f} Megapixels/second")
    print(f"Fastest: {names[np.argmin(times)]} - {min(times):.4f}s")
    print(f"Slowest: {names[np.argmax(times)]} - {max(times):.4f}s")
    print(f"Performance analysis saved in '{output_dir}/' folder")

def main():
    """Main function for single image test"""
    image_path = '../images/lenna.png'
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    
    start_time = time.time()
    original, magnitude, magnitude_norm, direction, gx, gy = serial_sobel_filter(image_path)
    end_time = time.time()

    print(f"Time taken for Sobel Filter: {end_time - start_time:.4f} seconds")

    # Display results
    fig = plt.figure(figsize=(18, 10))
    
    plt.subplot(2, 3, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.title('Gradient X (Gx)')
    vmax_x = np.max(np.abs(gx)) + 1e-9
    plt.imshow(gx, cmap='gray', vmin=-vmax_x, vmax=vmax_x)
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.title('Gradient Y (Gy)')
    vmax_y = np.max(np.abs(gy)) + 1e-9
    plt.imshow(gy, cmap='gray', vmin=-vmax_y, vmax=vmax_y)
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.title('Magnitude (Raw)')
    plt.imshow(magnitude, cmap='hot')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.title('Magnitude (Normalized)')
    plt.imshow(magnitude_norm, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.title('Gradient Direction')
    plt.imshow(direction, cmap='hsv')
    plt.colorbar(label='Radians')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('sobel_filter_comparison.png', dpi=150, bbox_inches='tight')
    print("Comparison saved as 'sobel_filter_comparison.png'")
    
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
