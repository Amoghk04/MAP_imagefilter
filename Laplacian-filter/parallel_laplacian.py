# Laplacian Filter using Parallel Processing
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image
from multiprocessing import Pool, cpu_count
from functools import partial

def laplacian_naive(image: np.ndarray, diagonal: bool = False, mode: str = "reflect") -> np.ndarray:
    """Loop-based Laplacian used inside worker processes."""
    padded = np.pad(image, 1, mode=mode)
    h, w = image.shape
    lap = np.empty((h, w), dtype=np.float64)
    for i in range(h):
        pi = i + 1
        for j in range(w):
            pj = j + 1
            center = padded[pi, pj]
            value = -4.0 * center
            value += padded[pi - 1, pj] + padded[pi + 1, pj]
            value += padded[pi, pj - 1] + padded[pi, pj + 1]
            if diagonal:
                value += padded[pi - 1, pj - 1] + padded[pi - 1, pj + 1]
                value += padded[pi + 1, pj - 1] + padded[pi + 1, pj + 1]
                value -= 4.0 * center
            lap[i, j] = value
    return lap

def apply_laplacian_chunk(image_chunk):
    """Apply Laplacian filter to a single chunk (vectorized)."""
    return laplacian_naive(image_chunk, diagonal=False, mode="reflect")

def normalize_laplacian(laplacian_image, percentiles=(1.0, 99.0), gamma=0.8):
    """Normalize Laplacian magnitude for visualization with contrast stretching.

    Parameters
    ----------
    laplacian_image : np.ndarray
        Raw Laplacian values (can be negative).
    percentiles : tuple(float, float)
        Low/high percentiles for robust min/max.
    gamma : float
        Gamma correction (<1 to boost mid tones).
    """
    mag = np.abs(laplacian_image)
    lo, hi = np.percentile(mag, percentiles)
    if hi <= lo:
        lo, hi = mag.min(), mag.max()
    if hi == lo:
        return np.zeros_like(mag, dtype=np.uint8)
    scaled = np.clip((mag - lo) / (hi - lo), 0, 1)
    if abs(gamma - 1.0) > 1e-9:
        scaled = scaled ** gamma
    return (scaled * 255).astype(np.uint8)

def split_image_grid_with_overlap(image, grid_size, overlap=1):
    """Split image into grid of chunks with a 1-pixel halo for correct borders.

    Returns
    -------
    chunks : list[np.ndarray]
        Each chunk includes the halo. The Laplacian should be computed on full chunk,
        then cropped back to the core region.
    cores : list[tuple]
        Each tuple (sh, eh, sw, ew) gives the position of the core region in the
        final image coordinates.
    trims : list[tuple]
        Each tuple (top, bottom, left, right) tells how many pixels to trim from
        the processed chunk to remove the halo.
    """
    h, w = image.shape
    rows, cols = grid_size
    chunk_h = h // rows
    chunk_w = w // cols
    chunks, cores, trims = [], [], []
    for i in range(rows):
        for j in range(cols):
            sh = i * chunk_h
            eh = (i + 1) * chunk_h if i < rows - 1 else h
            sw = j * chunk_w
            ew = (j + 1) * chunk_w if j < cols - 1 else w

            # Compute halo-extended bounds
            pad_top = overlap if sh > 0 else 0
            pad_bot = overlap if eh < h else 0
            pad_left = overlap if sw > 0 else 0
            pad_right = overlap if ew < w else 0

            ext_sh = sh - pad_top
            ext_eh = eh + pad_bot
            ext_sw = sw - pad_left
            ext_ew = ew + pad_right

            chunk = image[ext_sh:ext_eh, ext_sw:ext_ew]
            chunks.append(chunk)
            cores.append((sh, eh, sw, ew))
            trims.append((pad_top, pad_bot, pad_left, pad_right))
    return chunks, cores, trims

def parallel_laplacian_filter_grid(image_path):
    """Grid-based parallel implementation of Laplacian filter"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    
    # Calculate optimal grid size based on image size
    total_cores = cpu_count()
    h, w = image_np.shape
    pixels = h * w
    
    # Adaptive strategy: only use parallel for large enough images
    # Minimum chunk size should be at least 100x100 = 10,000 pixels for efficiency
    min_chunk_size = 10000
    
    # For larger images, use more processes
    if pixels > 5000000:  # > 5M pixels
        # Large images: use all cores
        grid_rows = min(int(np.sqrt(total_cores)), h // 100)
        grid_cols = min(total_cores // grid_rows, w // 100)
    elif pixels > 1000000:  # > 1M pixels
        # Medium-large images: use half the cores
        grid_rows = min(int(np.sqrt(total_cores // 2)), h // 100)
        grid_cols = min(total_cores // (2 * grid_rows), w // 100)
    elif pixels > 500000:  # > 500K pixels
        # Medium images: use quarter of cores
        grid_rows = min(2, h // 100)
        grid_cols = min(max(2, total_cores // 4), w // 100)
    else:  # Smaller images
        # Small images: minimal parallelization
        grid_rows = 1
        grid_cols = max(2, min(4, total_cores // 4))
    
    # Ensure minimum values
    grid_rows = max(1, grid_rows)
    grid_cols = max(1, grid_cols)
    
    # Calculate actual chunk size
    chunk_size = (h // grid_rows) * (w // grid_cols)
    
    # If chunks are too small, reduce parallelization
    if chunk_size < min_chunk_size and grid_rows * grid_cols > 1:
        # Reduce to fewer, larger chunks
        total_chunks = max(1, pixels // min_chunk_size)
        grid_rows = max(1, int(np.sqrt(total_chunks)))
        grid_cols = max(1, total_chunks // grid_rows)
    
    chunks, cores, trims = split_image_grid_with_overlap(image_np, (grid_rows, grid_cols), overlap=1)
    
    # For very small images or single chunk, use serial processing
    if len(chunks) == 1:
        laplacian_image = apply_laplacian_chunk(chunks[0])
    else:
        # Process in parallel
        with Pool(processes=len(chunks)) as pool:
            laplacian_chunks = pool.map(apply_laplacian_chunk, chunks)
        
        # Reconstruct image from grid (crop halos)
        laplacian_image = np.zeros((h, w), dtype=np.float64)
        for processed, core, trim in zip(laplacian_chunks, cores, trims):
            sh, eh, sw, ew = core
            top, bot, left, right = trim
            cropped = processed[top: processed.shape[0]-bot if bot else None,
                                left: processed.shape[1]-right if right else None]
            laplacian_image[sh:eh, sw:ew] = cropped
    
    # Normalize
    laplacian_normalized = normalize_laplacian(laplacian_image)
    
    return image_np.astype(np.uint8), laplacian_image, laplacian_normalized

def test_multiple_images():
    """Test parallel implementation with multiple images"""
    image_paths = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana'),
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
    
    print("=== Parallel Laplacian Filter - Multiple Image Test ===")
    print(f"Available CPU cores: {cpu_count()}")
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
        original_image, laplacian_image, laplacian_normalized = parallel_laplacian_filter_grid(image_path)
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
        
        print(f"Parallel processing time: {processing_time:.4f} seconds")
        
        # Save individual images
        save_result_images(original_image, laplacian_image, laplacian_normalized, 
                          image_name, processing_time)
    
    # Create comprehensive analysis
    create_image_analysis(results)
    
    return results

def save_result_images(original, laplacian, laplacian_normalized, image_name, timing):
    """Save result images for each test"""
    output_dir = "parallel_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/{image_name}_original.png")
    Image.fromarray(laplacian_normalized).save(f"{output_dir}/{image_name}_parallel_laplacian.png")
    
    # Save comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 2)
    plt.title(f'Laplacian (Raw)\nTime: {timing:.4f}s')
    vmax = np.max(np.abs(laplacian)) + 1e-9
    plt.imshow(laplacian, cmap='gray', vmin=-vmax, vmax=vmax)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title(f'Laplacian (Raw)\nTime: {timing:.4f}s')
    vmax = np.max(np.abs(laplacian)) + 1e-9
    plt.imshow(laplacian, cmap='gray', vmin=-vmax, vmax=vmax)
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title('Laplacian (Normalized)')
    plt.imshow(laplacian_normalized, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/parallel_{image_name}_comparison.png', dpi=150, bbox_inches='tight')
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
    bars = plt.bar(names, times, color='dodgerblue', alpha=0.7)
    plt.ylabel('Time (seconds)')
    plt.title('Parallel Processing Time by Image')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, time in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.4f}s', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Processing time vs image size
    plt.subplot(2, 3, 2)
    plt.scatter([s/1e6 for s in sizes], times, s=200, c='dodgerblue', alpha=0.6, edgecolors='black', linewidth=2)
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
        plt.title(f'{result["name"]}\n{result["time"]:.4f}s ({cpu_count()} cores)')
        plt.axis('off')
    
    plt.tight_layout()
    output_dir = "parallel_results"
    plt.savefig(f'{output_dir}/parallel_performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Parallel Performance Summary ===")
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
    print(f"Available CPU cores: {cpu_count()}")
    
    start_time = time.time()
    original_image, laplacian_image, laplacian_normalized = parallel_laplacian_filter_grid(image_path)
    end_time = time.time()

    print(f"Time taken for Parallel Laplacian Filter: {end_time - start_time:.4f} seconds")
    
    # Save and display results
    save_result_images(original_image, laplacian_image, laplacian_normalized, 
                      'Lenna', end_time - start_time)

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
