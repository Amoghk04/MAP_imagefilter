# Serial CLAHE (Contrast Limited Adaptive Histogram Equalization) implementation
# Pure Python with naive loops for baseline performance comparison
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import time
import os

def compute_histogram(tile, bins=256):
    """
    Compute histogram for a tile using naive loops.
    
    Args:
        tile: 2D numpy array of pixel values
        bins: Number of histogram bins (default 256 for grayscale)
    
    Returns:
        histogram: Array of bin counts
    """
    histogram = np.zeros(bins, dtype=np.int32)
    
    for i in range(tile.shape[0]):
        for j in range(tile.shape[1]):
            pixel_value = int(tile[i, j])
            if 0 <= pixel_value < bins:
                histogram[pixel_value] += 1
    
    return histogram

def clip_histogram(histogram, clip_limit):
    """
    Clip histogram to limit contrast enhancement.
    Redistributes clipped pixels across all bins.
    
    Args:
        histogram: Input histogram
        clip_limit: Maximum allowed bin height
    
    Returns:
        clipped_histogram: Histogram after clipping
    """
    clipped = histogram.copy()
    
    # Find pixels that exceed clip limit
    clipped_pixels = 0
    for i in range(len(histogram)):
        if clipped[i] > clip_limit:
            clipped_pixels += clipped[i] - clip_limit
            clipped[i] = clip_limit
    
    # Redistribute clipped pixels uniformly
    redistribution = clipped_pixels // len(histogram)
    for i in range(len(clipped)):
        clipped[i] += redistribution
    
    # Handle remaining pixels
    remainder = clipped_pixels - (redistribution * len(histogram))
    for i in range(remainder):
        clipped[i] += 1
    
    return clipped

def create_cdf(histogram):
    """
    Create cumulative distribution function from histogram.
    
    Args:
        histogram: Input histogram
    
    Returns:
        cdf: Cumulative distribution function
    """
    cdf = np.zeros(len(histogram), dtype=np.float64)
    cumsum = 0
    
    for i in range(len(histogram)):
        cumsum += histogram[i]
        cdf[i] = cumsum
    
    # Normalize CDF to [0, 255] range
    if cdf[-1] > 0:
        for i in range(len(cdf)):
            cdf[i] = (cdf[i] - cdf[0]) / (cdf[-1] - cdf[0]) * 255.0
    
    return cdf

def equalize_tile(tile, clip_limit):
    """
    Apply histogram equalization to a single tile with contrast limiting.
    
    Args:
        tile: 2D numpy array of pixel values
        clip_limit: Clip limit for contrast limiting
    
    Returns:
        mapping: Lookup table for pixel value transformation
    """
    # Compute histogram
    histogram = compute_histogram(tile)
    
    # Clip histogram
    clipped_hist = clip_histogram(histogram, clip_limit)
    
    # Create CDF and use as mapping function
    mapping = create_cdf(clipped_hist)
    
    return mapping

def bilinear_interpolate(x, y, tile_mappings, tile_centers):
    """
    Perform bilinear interpolation between tile mappings.
    
    Args:
        x, y: Pixel coordinates
        tile_mappings: List of mapping functions for each tile
        tile_centers: List of (center_x, center_y) for each tile
    
    Returns:
        interpolated_value: Interpolated pixel value
    """
    # Find the 4 nearest tile centers
    distances = []
    for idx, (cx, cy) in enumerate(tile_centers):
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        distances.append((dist, idx))
    
    distances.sort()
    
    # Use nearest tile if point is inside a tile
    if len(distances) > 0:
        return distances[0][1]
    
    return 0

def clahe_naive(image, tile_size=(8, 8), clip_limit=2.0):
    """
    Apply CLAHE using naive nested loops.
    
    Args:
        image: 2D grayscale image array
        tile_size: Size of tiles (height, width)
        clip_limit: Contrast clip limit (higher = more contrast)
    
    Returns:
        result: CLAHE-enhanced image
    """
    h, w = image.shape
    tile_h, tile_w = tile_size
    
    # Calculate number of tiles
    n_tiles_y = (h + tile_h - 1) // tile_h
    n_tiles_x = (w + tile_w - 1) // tile_w
    
    print(f"  Processing {n_tiles_x}x{n_tiles_y} = {n_tiles_x * n_tiles_y} tiles")
    
    # Create result array
    result = np.zeros_like(image, dtype=np.float64)
    
    # Process each tile
    tile_mappings = []
    tile_centers = []
    
    # Calculate clip limit in terms of pixel count
    pixels_per_tile = tile_h * tile_w
    clip_limit_pixels = int(clip_limit * pixels_per_tile / 256.0)
    
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            # Calculate tile boundaries
            y_start = ty * tile_h
            y_end = min(y_start + tile_h, h)
            x_start = tx * tile_w
            x_end = min(x_start + tile_w, w)
            
            # Extract tile
            tile = image[y_start:y_end, x_start:x_end]
            
            # Compute mapping for this tile
            mapping = equalize_tile(tile, clip_limit_pixels)
            
            # Store mapping and center
            tile_mappings.append(mapping)
            center_y = (y_start + y_end) // 2
            center_x = (x_start + x_end) // 2
            tile_centers.append((center_x, center_y))
    
    # Apply mappings to each pixel
    print("  Applying transformations...")
    tile_idx = 0
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            y_start = ty * tile_h
            y_end = min(y_start + tile_h, h)
            x_start = tx * tile_w
            x_end = min(x_start + tile_w, w)
            
            mapping = tile_mappings[tile_idx]
            
            # Apply mapping to all pixels in tile
            for i in range(y_start, y_end):
                for j in range(x_start, x_end):
                    pixel_val = int(image[i, j])
                    result[i, j] = mapping[pixel_val]
            
            tile_idx += 1
    
    return result.astype(np.uint8)

def serial_clahe_filter(image_path, tile_size=(8, 8), clip_limit=2.0):
    """
    Apply CLAHE filter using serial processing.
    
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
    
    print(f"  Image shape: {original.shape}")
    
    # Apply CLAHE
    result = clahe_naive(original, tile_size, clip_limit)
    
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
            family='monospace', bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.5})
    
    plt.suptitle(f'Serial CLAHE Filter Analysis: {image_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()

def test_multiple_images():
    """Test CLAHE on multiple images"""
    image_paths = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana')
    ]
    
    output_dir = "serial_results"
    os.makedirs(output_dir, exist_ok=True)
    
    print("=== Serial CLAHE Filter - Multiple Image Test ===")
    print(f"Testing {len(image_paths)} images\n")
    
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
        original, result = serial_clahe_filter(image_path, tile_size=(8, 8), clip_limit=2.0)
        processing_time = time.time() - start_time
        
        print(f"Serial processing time: {processing_time:.4f} seconds")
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
        plt.savefig(f'{output_dir}/{image_name}_serial_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save result image
        result_img = Image.fromarray(result)
        result_img.save(f'{output_dir}/{image_name}_serial_clahe.png')
    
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
        
        plt.suptitle('Serial CLAHE Filter - Summary of All Tests', fontsize=18, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/serial_clahe_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"=== Results saved in '{output_dir}/' folder ===")
        print(f"Generated {len(results)} individual analysis images")
        print("Generated summary comparison image")

if __name__ == "__main__":
    test_multiple_images()
