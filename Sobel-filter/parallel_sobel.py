# Parallel Sobel Filter - Edge Detection using Multiprocessing
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image
from multiprocessing import Pool, cpu_count

def sobel_naive(image: np.ndarray, mode: str = "reflect") -> tuple:
    """Compute Sobel edge detection using explicit Python loops.
    
    Used inside worker processes for parallel execution.
    """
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
    
    for i in range(h):
        for j in range(w):
            region = padded[i:i+3, j:j+3]
            gx[i, j] = np.sum(region * sobel_x)
            gy[i, j] = np.sum(region * sobel_y)
    
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx)
    
    return magnitude, direction, gx, gy

def apply_sobel_chunk(image_chunk):
    """Apply Sobel filter to a single chunk."""
    return sobel_naive(image_chunk, mode="reflect")

def normalize_sobel(magnitude: np.ndarray, percentiles=(1.0, 99.0), gamma=0.8) -> np.ndarray:
    """Normalize Sobel magnitude for visualization with contrast stretching."""
    lo, hi = np.percentile(magnitude, percentiles)
    if hi <= lo:
        lo, hi = magnitude.min(), magnitude.max()
    if hi == lo:
        return np.zeros_like(magnitude, dtype=np.uint8)
    scaled = np.clip((magnitude - lo) / (hi - lo), 0, 1)
    if abs(gamma - 1.0) > 1e-9:
        scaled = scaled ** gamma
    return (scaled * 255).astype(np.uint8)

def split_image_grid_with_overlap(image, grid_size, overlap=1):
    """Split image into grid of chunks with 1-pixel halo for correct borders."""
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

def parallel_sobel_filter_grid(image_path: str, enhance: bool = True):
    """Grid-based parallel implementation of Sobel filter."""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    
    # Calculate optimal grid size
    total_cores = cpu_count()
    h, w = image_np.shape
    pixels = h * w
    
    min_chunk_size = 10000
    
    # Adaptive strategy based on image size
    if pixels > 5000000:  # > 5M pixels
        grid_rows = min(int(np.sqrt(total_cores)), h // 100)
        grid_cols = min(total_cores // grid_rows, w // 100)
    elif pixels > 1000000:  # > 1M pixels
        grid_rows = min(int(np.sqrt(total_cores // 2)), h // 100)
        grid_cols = min(total_cores // (2 * grid_rows), w // 100)
    elif pixels > 500000:  # > 500K pixels
        grid_rows = min(2, h // 100)
        grid_cols = min(max(2, total_cores // 4), w // 100)
    else:  # Smaller images
        grid_rows = 1
        grid_cols = max(2, min(4, total_cores // 4))
    
    grid_rows = max(1, grid_rows)
    grid_cols = max(1, grid_cols)
    
    chunk_size = (h // grid_rows) * (w // grid_cols)
    
    if chunk_size < min_chunk_size and grid_rows * grid_cols > 1:
        total_chunks = max(1, pixels // min_chunk_size)
        grid_rows = max(1, int(np.sqrt(total_chunks)))
        grid_cols = max(1, total_chunks // grid_rows)
    
    chunks, cores, trims = split_image_grid_with_overlap(image_np, (grid_rows, grid_cols), overlap=1)
    
    # Process chunks
    if len(chunks) == 1:
        magnitude, direction, gx, gy = apply_sobel_chunk(chunks[0])
    else:
        with Pool(processes=len(chunks)) as pool:
            results_chunks = pool.map(apply_sobel_chunk, chunks)
        
        # Reconstruct images from chunks (crop halos)
        magnitude = np.zeros((h, w), dtype=np.float64)
        direction = np.zeros((h, w), dtype=np.float64)
        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)
        
        for result, core, trim in zip(results_chunks, cores, trims):
            mag_chunk, dir_chunk, gx_chunk, gy_chunk = result
            sh, eh, sw, ew = core
            top, bot, left, right = trim
            
            # Crop halo
            mag_cropped = mag_chunk[top: mag_chunk.shape[0]-bot if bot else None,
                                    left: mag_chunk.shape[1]-right if right else None]
            dir_cropped = dir_chunk[top: dir_chunk.shape[0]-bot if bot else None,
                                    left: dir_chunk.shape[1]-right if right else None]
            gx_cropped = gx_chunk[top: gx_chunk.shape[0]-bot if bot else None,
                                  left: gx_chunk.shape[1]-right if right else None]
            gy_cropped = gy_chunk[top: gy_chunk.shape[0]-bot if bot else None,
                                  left: gy_chunk.shape[1]-right if right else None]
            
            magnitude[sh:eh, sw:ew] = mag_cropped
            direction[sh:eh, sw:ew] = dir_cropped
            gx[sh:eh, sw:ew] = gx_cropped
            gy[sh:eh, sw:ew] = gy_cropped
    
    # Normalize
    if enhance:
        magnitude_norm = normalize_sobel(magnitude)
    else:
        mag_max = magnitude.max() if magnitude.max() > 0 else 1
        magnitude_norm = (magnitude / mag_max * 255).astype(np.uint8)
    
    return image_np.astype(np.uint8), magnitude, magnitude_norm, direction, gx, gy

def test_multiple_images():
    """Test parallel implementation with multiple images"""
    image_paths = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana')
    ]
    
    valid_images = []
    for path, name in image_paths:
        if os.path.exists(path):
            valid_images.append((path, name))
        else:
            print(f"Warning: Image not found at {path}")
    
    if not valid_images:
        print("Error: No valid images found")
        return
    
    print("=== Parallel Sobel Filter - Multiple Image Test ===")
    print(f"Available CPU cores: {cpu_count()}")
    print(f"Testing {len(valid_images)} images")
    
    results = []
    
    for image_path, image_name in valid_images:
        print(f"\n--- Testing {image_name} ---")
        print(f"Image path: {image_path}")
        
        with Image.open(image_path) as img:
            w, h = img.size
            print(f"Image size: {w}x{h} = {w*h:,} pixels")
        
        start_time = time.time()
        original, magnitude, magnitude_norm, direction, gx, gy = parallel_sobel_filter_grid(image_path)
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
        
        print(f"Parallel processing time: {processing_time:.4f} seconds")
        
        save_result_images(original, magnitude, magnitude_norm, direction, gx, gy,
                          image_name, processing_time)
    
    create_image_analysis(results)
    
    return results

def save_result_images(original, magnitude, magnitude_norm, direction, gx, gy,
                       image_name, timing):
    """Save result images for each test"""
    output_dir = "parallel_results"
    os.makedirs(output_dir, exist_ok=True)
    
    Image.fromarray(original).save(f"{output_dir}/{image_name}_original.png")
    Image.fromarray(magnitude_norm).save(f"{output_dir}/{image_name}_parallel_sobel.png")
    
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
    plt.title(f'Magnitude (Raw)\nTime: {timing:.4f}s')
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
    plt.savefig(f'{output_dir}/parallel_{image_name}_comprehensive.png',
                dpi=150, bbox_inches='tight')
    plt.close()

def create_image_analysis(results):
    """Create analysis across different images"""
    names = [r['name'] for r in results]
    times = [r['time'] for r in results]
    sizes = [r['size'][0] * r['size'][1] for r in results]
    
    fig = plt.figure(figsize=(20, 12))
    
    plt.subplot(3, 4, 1)
    bars = plt.bar(names, times, color='dodgerblue', alpha=0.7)
    plt.ylabel('Time (seconds)')
    plt.title('Parallel Processing Time by Image')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, time in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.3f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.subplot(3, 4, 2)
    plt.scatter([s/1e6 for s in sizes], times, s=200, c='dodgerblue',
                alpha=0.6, edgecolors='black', linewidth=2)
    for i, name in enumerate(names):
        plt.annotate(name, (sizes[i]/1e6, times[i]), xytext=(5, 5),
                    textcoords='offset points', fontsize=9)
    plt.xlabel('Image Size (Megapixels)')
    plt.ylabel('Time (seconds)')
    plt.title('Time vs Image Size')
    plt.grid(True, alpha=0.3)
    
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
    
    plt.subplot(3, 4, 4)
    plt.axis('off')
    summary_text = f"""
    Parallel Sobel Summary
    
    Images Processed: {len(results)}
    CPU Cores: {cpu_count()}
    Avg Time: {np.mean(times):.3f}s
    Total Time: {sum(times):.3f}s
    Avg Efficiency: {np.mean(efficiency):.2f} MP/s
    
    Fastest: {names[np.argmin(times)]}
    Time: {min(times):.3f}s
    
    Slowest: {names[np.argmax(times)]}
    Time: {max(times):.3f}s
    """
    plt.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    for i, result in enumerate(results):
        row = 1 + (i // 3)
        col = 1 + (i % 3)
        plt.subplot(3, 4, row * 4 + col)
        plt.imshow(result['magnitude_norm'], cmap='gray')
        plt.title(f'{result["name"]}\n{result["time"]:.3f}s ({cpu_count()} cores)')
        plt.axis('off')
    
    plt.suptitle('Parallel Sobel Filter - Performance Analysis',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_dir = "parallel_results"
    plt.savefig(f'{output_dir}/parallel_performance_analysis.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Parallel Performance Summary ===")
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
    print(f"Available CPU cores: {cpu_count()}")
    
    start_time = time.time()
    original, magnitude, magnitude_norm, direction, gx, gy = parallel_sobel_filter_grid(image_path)
    end_time = time.time()

    print(f"Time taken for Parallel Sobel Filter: {end_time - start_time:.4f} seconds")
    
    save_result_images(original, magnitude, magnitude_norm, direction, gx, gy,
                      'Lenna', end_time - start_time)

if __name__ == "__main__":
    try:
        test_multiple_images()
        
        print("\n" + "="*50)
        print("For single image test, call main() function")
        print("="*50)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()
