# Parallel CLAHE (Contrast Limited Adaptive Histogram Equalization) implementation
# Using multiprocessing for parallel tile processing
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import time
import os
from multiprocessing import Pool, cpu_count

def compute_histogram(tile, bins=256):
    """Compute histogram for a tile using naive loops"""
    histogram = np.zeros(bins, dtype=np.int32)
    
    for i in range(tile.shape[0]):
        for j in range(tile.shape[1]):
            pixel_value = int(tile[i, j])
            if 0 <= pixel_value < bins:
                histogram[pixel_value] += 1
    
    return histogram

def clip_histogram(histogram, clip_limit):
    """Clip histogram to limit contrast enhancement"""
    clipped = histogram.copy()
    
    clipped_pixels = 0
    for i in range(len(histogram)):
        if clipped[i] > clip_limit:
            clipped_pixels += clipped[i] - clip_limit
            clipped[i] = clip_limit
    
    redistribution = clipped_pixels // len(histogram)
    for i in range(len(clipped)):
        clipped[i] += redistribution
    
    remainder = clipped_pixels - (redistribution * len(histogram))
    for i in range(remainder):
        clipped[i] += 1
    
    return clipped

def create_cdf(histogram):
    """Create cumulative distribution function from histogram"""
    cdf = np.zeros(len(histogram), dtype=np.float64)
    cumsum = 0
    
    for i in range(len(histogram)):
        cumsum += histogram[i]
        cdf[i] = cumsum
    
    if cdf[-1] > 0:
        for i in range(len(cdf)):
            cdf[i] = (cdf[i] - cdf[0]) / (cdf[-1] - cdf[0]) * 255.0
    
    return cdf

def equalize_tile(tile, clip_limit):
    """Apply histogram equalization to a single tile"""
    histogram = compute_histogram(tile)
    clipped_hist = clip_histogram(histogram, clip_limit)
    mapping = create_cdf(clipped_hist)
    return mapping

def process_tile_chunk(args):
    """
    Process a chunk of tiles in parallel.
    Each worker processes multiple tiles.
    
    Args:
        args: Tuple of (image, tile_indices, tile_size, clip_limit_pixels)
    
    Returns:
        List of (tile_index, tile_result, mapping)
    """
    image, tile_indices, tile_size, clip_limit_pixels = args
    tile_h, tile_w = tile_size
    h, w = image.shape
    
    results = []
    
    for tile_idx in tile_indices:
        # Calculate tile position
        n_tiles_x = (w + tile_w - 1) // tile_w
        ty = tile_idx // n_tiles_x
        tx = tile_idx % n_tiles_x
        
        # Calculate tile boundaries
        y_start = ty * tile_h
        y_end = min(y_start + tile_h, h)
        x_start = tx * tile_w
        x_end = min(x_start + tile_w, w)
        
        # Extract tile
        tile = image[y_start:y_end, x_start:x_end]
        
        # Compute mapping for this tile
        mapping = equalize_tile(tile, clip_limit_pixels)
        
        # Apply mapping to tile
        tile_result = np.zeros_like(tile, dtype=np.float64)
        for i in range(tile.shape[0]):
            for j in range(tile.shape[1]):
                pixel_val = int(tile[i, j])
                tile_result[i, j] = mapping[pixel_val]
        
        results.append((tile_idx, tile_result.astype(np.uint8), (y_start, y_end, x_start, x_end)))
    
    return results

def parallel_clahe_filter(image_path, tile_size=(8, 8), clip_limit=2.0):
    """
    Apply CLAHE filter using parallel processing.
    
    Args:
        image_path: Path to input image
        tile_size: Size of tiles (height, width)
        clip_limit: Contrast clip limit
    
    Returns:
        original: Original grayscale image
        result: CLAHE-enhanced image
    """
    # Load image
    with Image.open(image_path) as img:
        if img.mode != 'L':
            img = img.convert('L')
        original = np.array(img, dtype=np.uint8)
    
    h, w = original.shape
    tile_h, tile_w = tile_size
    
    # Calculate number of tiles
    n_tiles_y = (h + tile_h - 1) // tile_h
    n_tiles_x = (w + tile_w - 1) // tile_w
    total_tiles = n_tiles_x * n_tiles_y
    
    print(f"  Image shape: {original.shape}")
    print(f"  Processing {n_tiles_x}x{n_tiles_y} = {total_tiles} tiles")
    
    # Calculate clip limit in terms of pixel count
    pixels_per_tile = tile_h * tile_w
    clip_limit_pixels = int(clip_limit * pixels_per_tile / 256.0)
    
    # Distribute tiles across workers
    n_workers = cpu_count()
    tiles_per_worker = max(1, total_tiles // n_workers)
    
    print(f"  Using {n_workers} workers, ~{tiles_per_worker} tiles per worker")
    
    # Create work chunks
    tile_indices = list(range(total_tiles))
    work_chunks = []
    
    for i in range(0, total_tiles, tiles_per_worker):
        chunk_indices = tile_indices[i:i + tiles_per_worker]
        work_chunks.append((original, chunk_indices, tile_size, clip_limit_pixels))
    
    # Process tiles in parallel
    print("  Processing tiles in parallel...")
    with Pool(n_workers) as pool:
        chunk_results = pool.map(process_tile_chunk, work_chunks)
    
    # Reconstruct result image
    result = np.zeros_like(original, dtype=np.uint8)
    
    for chunk in chunk_results:
        for tile_idx, tile_result, (y_start, y_end, x_start, x_end) in chunk:
            result[y_start:y_end, x_start:x_end] = tile_result
    
    return original, result

def create_comparison_visualization(original, result, processing_time, image_name):
    """Create detailed comparison visualization"""
    plt.figure(figsize=(20, 10))
    
    # Original image
    plt.subplot(2, 4, 1)
    plt.imshow(original, cmap='gray', vmin=0, vmax=255)
    plt.title('Original Image', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # CLAHE result
    plt.subplot(2, 4, 2)
    plt.imshow(result, cmap='gray', vmin=0, vmax=255)
    plt.title(f'CLAHE Enhanced\nTime: {processing_time:.4f}s', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Side-by-side comparison
    plt.subplot(2, 4, 3)
    combined = np.hstack([original, result])
    plt.imshow(combined, cmap='gray', vmin=0, vmax=255)
    plt.title('Side-by-Side: Original | Enhanced', fontsize=14, fontweight='bold')
    plt.axis('off')
    _, w = original.shape
    plt.axvline(x=w-0.5, color='red', linewidth=3)
    
    # Difference map
    plt.subplot(2, 4, 4)
    diff = np.abs(result.astype(np.float32) - original.astype(np.float32))
    plt.imshow(diff, cmap='hot')
    plt.title(f'Difference Map\nMax: {np.max(diff):.1f}, Mean: {np.mean(diff):.1f}', fontsize=14)
    plt.colorbar()
    plt.axis('off')
    
    # Original histogram
    plt.subplot(2, 4, 5)
    plt.hist(original.flatten(), bins=256, range=(0, 256), color='steelblue', alpha=0.7)
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title('Original Histogram', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 255)
    
    # CLAHE histogram
    plt.subplot(2, 4, 6)
    plt.hist(result.flatten(), bins=256, range=(0, 256), color='coral', alpha=0.7)
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title('CLAHE Histogram', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 255)
    
    # Overlaid histograms
    plt.subplot(2, 4, 7)
    plt.hist(original.flatten(), bins=256, range=(0, 256), color='steelblue', alpha=0.5, label='Original')
    plt.hist(result.flatten(), bins=256, range=(0, 256), color='coral', alpha=0.5, label='CLAHE')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title('Histogram Comparison', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 255)
    
    # Statistics
    plt.subplot(2, 4, 8)
    plt.axis('off')
    stats_text = f"""
    Image: {image_name}
    Size: {original.shape[0]}x{original.shape[1]}
    Pixels: {original.size:,}
    Workers: {cpu_count()}
    
    Original Statistics:
      Mean: {np.mean(original):.2f}
      Std: {np.std(original):.2f}
      Min: {np.min(original)}
      Max: {np.max(original)}
    
    CLAHE Statistics:
      Mean: {np.mean(result):.2f}
      Std: {np.std(result):.2f}
      Min: {np.min(result)}
      Max: {np.max(result)}
    
    Processing Time: {processing_time:.4f}s
    """
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox={'boxstyle': 'round', 'facecolor': 'lightblue', 'alpha': 0.5})
    
    plt.suptitle(f'Parallel CLAHE Filter Analysis: {image_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()

def test_multiple_images():
    """Test CLAHE on multiple images"""
    image_paths = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana')
    ]
    
    output_dir = "parallel_results"
    os.makedirs(output_dir, exist_ok=True)
    
    print("=== Parallel CLAHE Filter - Multiple Image Test ===")
    print(f"Testing {len(image_paths)} images")
    print(f"Available CPU cores: {cpu_count()}\n")
    
    results = []
    
    for image_path, image_name in image_paths:
        if not os.path.exists(image_path):
            print(f"Warning: Image not found at {image_path}")
            continue
        
        print(f"--- Testing {image_name} ---")
        print(f"Image path: {image_path}")
        
        # Load image to get size
        with Image.open(image_path) as img:
            w, h = img.size
            print(f"Image size: {w}x{h} = {w*h:,} pixels")
        
        # Process with timing
        start_time = time.time()
        original, result = parallel_clahe_filter(image_path, tile_size=(8, 8), clip_limit=2.0)
        processing_time = time.time() - start_time
        
        print(f"Parallel processing time: {processing_time:.4f} seconds")
        print()
        
        results.append({
            'name': image_name,
            'path': image_path,
            'original': original,
            'result': result,
            'time': processing_time
        })
        
        # Create visualization
        create_comparison_visualization(original, result, processing_time, image_name)
        plt.savefig(f'{output_dir}/{image_name}_parallel_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save result image
        result_img = Image.fromarray(result)
        result_img.save(f'{output_dir}/{image_name}_parallel_clahe.png')
    
    # Create summary plot
    if results:
        plt.figure(figsize=(20, 12))
        
        n_images = len(results)
        for idx, result_data in enumerate(results):
            # Original images
            plt.subplot(3, n_images, idx + 1)
            plt.imshow(result_data['original'], cmap='gray')
            plt.title(f"{result_data['name']}\n(Original)", fontsize=12)
            plt.axis('off')
            
            # CLAHE results
            plt.subplot(3, n_images, n_images + idx + 1)
            plt.imshow(result_data['result'], cmap='gray')
            plt.title(f"CLAHE Enhanced\n{result_data['time']:.4f}s", fontsize=12)
            plt.axis('off')
            
            # Histograms
            plt.subplot(3, n_images, 2*n_images + idx + 1)
            plt.hist(result_data['original'].flatten(), bins=50, alpha=0.5, label='Original', color='steelblue')
            plt.hist(result_data['result'].flatten(), bins=50, alpha=0.5, label='CLAHE', color='coral')
            plt.title(f"{result_data['name']}", fontsize=11)
            plt.xlabel('Pixel Value', fontsize=10)
            plt.ylabel('Frequency', fontsize=10)
            plt.legend(fontsize=9)
            plt.grid(True, alpha=0.3)
        
        plt.suptitle(f'Parallel CLAHE Filter ({cpu_count()} cores) - Summary of All Tests',
                     fontsize=18, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/parallel_clahe_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"=== Results saved in '{output_dir}/' folder ===")
        print(f"Generated {len(results)} individual analysis images")
        print("Generated summary comparison image")

if __name__ == "__main__":
    test_multiple_images()
