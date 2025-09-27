# Gaussian Blur using Parallel Processing
import cv2
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
from multiprocessing import Pool, cpu_count
from functools import partial
import threading

def apply_gaussian_blur_chunk(image_chunk, sigma):
    """Apply Gaussian blur to a single chunk"""
    return gaussian_filter(image_chunk, sigma=sigma)

def apply_gaussian_blur_chunk_with_overlap(args):
    """Apply Gaussian blur to chunk with overlap handling"""
    chunk, sigma, _ = args  # overlap parameter for future use
    return gaussian_filter(chunk, sigma=sigma)

def get_chunk_stats(chunk):
    """Calculate statistics for a single chunk"""
    return {
        'mean': np.mean(chunk),
        'std': np.std(chunk),
        'min': np.min(chunk),
        'max': np.max(chunk),
        'size': chunk.size
    }

def process_image_stats_parallel(image_chunks):
    """Calculate image statistics in parallel"""
    with Pool() as pool:
        stats = pool.map(get_chunk_stats, image_chunks)
    
    return stats

def split_image_horizontal(image, num_chunks):
    """Split image horizontally into chunks"""
    return np.array_split(image, num_chunks, axis=0)

def split_image_vertical(image, num_chunks):
    """Split image vertically into chunks"""
    return np.array_split(image, num_chunks, axis=1)

def split_image_grid(image, grid_size):
    """Split image into a grid for maximum parallelization"""
    h, w = image.shape
    rows, cols = grid_size
    
    chunk_h = h // rows
    chunk_w = w // cols
    
    chunks = []
    positions = []
    
    for i in range(rows):
        for j in range(cols):
            start_h = i * chunk_h
            end_h = (i + 1) * chunk_h if i < rows - 1 else h
            start_w = j * chunk_w
            end_w = (j + 1) * chunk_w if j < cols - 1 else w
            
            chunk = image[start_h:end_h, start_w:end_w]
            chunks.append(chunk)
            positions.append((start_h, end_h, start_w, end_w))
    
    return chunks, positions

def apply_gaussian_blur_parallel_horizontal(image_path, sigma):
    """Apply Gaussian blur using horizontal splitting"""
    # Load image in parallel thread
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)

    # Get optimal number of chunks
    num_chunks = min(cpu_count(), image_np.shape[0] // 50)  # Ensure reasonable chunk size
    num_chunks = max(1, num_chunks)
    
    print(f"Using {num_chunks} processes for horizontal splitting")
    
    # Split image into chunks
    image_chunks = split_image_horizontal(image_np, num_chunks)
    
    # Process statistics in parallel
    stats = process_image_stats_parallel(image_chunks)
    print(f"Image stats calculated for {len(stats)} chunks")

    # Apply blur in parallel
    with Pool(processes=num_chunks) as pool:
        blur_func = partial(apply_gaussian_blur_chunk, sigma=sigma)
        blurred_chunks = pool.map(blur_func, image_chunks)

    # Merge blurred chunks
    blurred_image = np.concatenate(blurred_chunks, axis=0)

    return image_np, blurred_image

def apply_gaussian_blur_parallel_grid(image_path, sigma):
    """Apply Gaussian blur using grid-based splitting for maximum parallelization"""
    # Load image
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    
    # Calculate optimal grid size
    total_cores = cpu_count()
    grid_rows = int(np.sqrt(total_cores))
    grid_cols = total_cores // grid_rows
    
    print(f"Using {grid_rows}x{grid_cols} grid ({grid_rows * grid_cols} processes) for maximum parallelization")
    
    # Split image into grid
    chunks, positions = split_image_grid(image_np, (grid_rows, grid_cols))
    
    # Process in parallel
    with Pool(processes=len(chunks)) as pool:
        blur_func = partial(apply_gaussian_blur_chunk, sigma=sigma)
        blurred_chunks = pool.map(blur_func, chunks)
    
    # Reconstruct image from grid
    h, w = image_np.shape
    blurred_image = np.zeros((h, w), dtype=image_np.dtype)
    
    for i, (chunk, pos) in enumerate(zip(blurred_chunks, positions)):
        start_h, end_h, start_w, end_w = pos
        blurred_image[start_h:end_h, start_w:end_w] = chunk
    
    return image_np, blurred_image

def apply_gaussian_blur_parallel_adaptive(image_path, sigma):
    """Adaptively choose the best parallel strategy based on image size"""
    # Load image to check dimensions
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    h, w = image_np.shape
    
    # Choose strategy based on image characteristics
    if h > w and h > 1000:  # Tall image
        print("Using horizontal splitting for tall image")
        return apply_gaussian_blur_parallel_horizontal(image_path, sigma)
    elif w > h and w > 1000:  # Wide image  
        print("Using vertical splitting for wide image")
        return apply_gaussian_blur_parallel_vertical(image_path, sigma)
    elif min(h, w) > 500:  # Large image
        print("Using grid splitting for large image")
        return apply_gaussian_blur_parallel_grid(image_path, sigma)
    else:  # Small image
        print("Using horizontal splitting for small image")
        return apply_gaussian_blur_parallel_horizontal(image_path, sigma)

def apply_gaussian_blur_parallel_vertical(image_path, sigma):
    """Apply Gaussian blur using vertical splitting"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)

    num_chunks = min(cpu_count(), image_np.shape[1] // 50)
    num_chunks = max(1, num_chunks)
    
    print(f"Using {num_chunks} processes for vertical splitting")
    
    image_chunks = split_image_vertical(image_np, num_chunks)

    with Pool(processes=num_chunks) as pool:
        blur_func = partial(apply_gaussian_blur_chunk, sigma=sigma)
        blurred_chunks = pool.map(blur_func, image_chunks)

    blurred_image = np.concatenate(blurred_chunks, axis=1)
    return image_np, blurred_image

def save_images_parallel(original, blurred, sigma, method_name, timing):
    """Save images efficiently"""
    # Save comparison image
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f'{method_name} Blurred (σ={sigma})\nTime: {timing:.4f}s')
    plt.imshow(blurred, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    filename = f'parallel_{method_name.lower()}_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison saved as '{filename}'")
    
    # Save individual blurred image
    plt.figure(figsize=(8, 6))
    plt.imshow(blurred, cmap='gray')
    plt.title(f'{method_name} Blurred (σ={sigma})')
    plt.axis('off')
    filename = f'parallel_{method_name.lower()}_blurred.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Blurred image saved as '{filename}'")

def compare_methods_parallel(image_path, sigma):
    """Compare different parallel methods and their performance"""
    methods = {
        'Horizontal': apply_gaussian_blur_parallel_horizontal,
        'Grid': apply_gaussian_blur_parallel_grid,
        'Adaptive': apply_gaussian_blur_parallel_adaptive
    }
    
    results = {}
    
    for method_name, method_func in methods.items():
        print(f"\n--- Testing {method_name} Method ---")
        start_time = time.time()
        original, blurred = method_func(image_path, sigma)
        end_time = time.time()
        
        timing = end_time - start_time
        results[method_name] = {
            'time': timing,
            'original': original,
            'blurred': blurred
        }
        
        print(f"{method_name} method completed in: {timing:.4f} seconds")
        
        # Save results in parallel
        save_images_parallel(original, blurred, sigma, method_name, timing)
    
    return results

def create_comprehensive_comparison(results, sigma):
    """Create a comprehensive comparison of all methods"""
    methods = list(results.keys())
    n_methods = len(methods)
    
    fig, axes = plt.subplots(2, n_methods + 1, figsize=(20, 10))
    fig.suptitle(f'Comprehensive Parallel Gaussian Blur Comparison (σ={sigma})', fontsize=16)
    
    # Show original image
    original = results[methods[0]]['original']
    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')  # Empty space
    
    # Show results for each method
    for i, method in enumerate(methods):
        blurred = results[method]['blurred']
        timing = results[method]['time']
        
        axes[0, i + 1].imshow(blurred, cmap='gray')
        axes[0, i + 1].set_title(f'{method} Method\n{timing:.4f}s')
        axes[0, i + 1].axis('off')
        
        # Show difference from original
        diff = np.abs(original.astype(float) - blurred.astype(float))
        axes[1, i + 1].imshow(diff, cmap='hot')
        axes[1, i + 1].set_title(f'Difference Map\nMax diff: {np.max(diff):.1f}')
        axes[1, i + 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('comprehensive_parallel_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Comprehensive comparison saved as 'comprehensive_parallel_comparison.png'")

def parallel_gaussian_blur_grid(image_path, sigma):
    """Grid-based parallel implementation matching scalability_test.py"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    
    # Calculate optimal grid size based on image size
    total_cores = cpu_count()
    h, w = image_np.shape
    
    # For larger images, use more processes
    if h * w > 1000000:  # > 1M pixels
        grid_rows = int(np.sqrt(total_cores))
        grid_cols = total_cores // grid_rows
    elif h * w > 250000:  # > 250K pixels
        grid_rows = max(2, int(np.sqrt(total_cores // 2)))
        grid_cols = max(2, total_cores // (2 * grid_rows))
    else:  # Smaller images
        grid_rows = 2
        grid_cols = min(4, total_cores // 2)
    
    chunk_h = h // grid_rows
    chunk_w = w // grid_cols
    
    chunks = []
    positions = []
    
    for i in range(grid_rows):
        for j in range(grid_cols):
            start_h = i * chunk_h
            end_h = (i + 1) * chunk_h if i < grid_rows - 1 else h
            start_w = j * chunk_w
            end_w = (j + 1) * chunk_w if j < grid_cols - 1 else w
            
            chunk = image_np[start_h:end_h, start_w:end_w]
            chunks.append(chunk)
            positions.append((start_h, end_h, start_w, end_w))
    
    # Process in parallel
    with Pool(processes=len(chunks)) as pool:
        blur_func = partial(apply_gaussian_blur_chunk, sigma=sigma)
        blurred_chunks = pool.map(blur_func, chunks)
    
    # Reconstruct image from grid
    blurred_image = np.zeros((h, w), dtype=image_np.dtype)
    for chunk, pos in zip(blurred_chunks, positions):
        start_h, end_h, start_w, end_w = pos
        blurred_image[start_h:end_h, start_w:end_w] = chunk
    
    return image_np, blurred_image

def test_multiple_sigmas():
    """Test parallel implementation with multiple sigma values like scalability_test.py"""
    image_path = '../images/lenna.png'
    sigmas = [1, 3, 5, 10, 15, 20, 30]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print("=== Parallel Gaussian Blur - Multiple Sigma Test ===")
    print(f"Image: {image_path}")
    print(f"Available CPU cores: {cpu_count()}")
    print(f"Testing sigma values: {sigmas}")
    
    # Get image info
    with Image.open(image_path) as img:
        w, h = img.size
        print(f"Image size: {w}x{h} = {w*h:,} pixels")
    
    results = []
    
    for sigma in sigmas:
        print(f"\n--- Testing σ={sigma} ---")
        
        start_time = time.time()
        original_image, blurred_image = parallel_gaussian_blur_grid(image_path, sigma)
        end_time = time.time()
        
        processing_time = end_time - start_time
        results.append({
            'sigma': sigma,
            'time': processing_time,
            'original': original_image,
            'blurred': blurred_image
        })
        
        print(f"Parallel processing time: {processing_time:.4f} seconds")
        
        # Save individual images
        save_result_images(original_image, blurred_image, sigma, processing_time)
    
    # Create comprehensive analysis
    create_sigma_analysis(results)
    
    return results

def save_result_images(original, blurred, sigma, timing):
    """Save result images for each sigma"""
    output_dir = "parallel_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/original.png")
    Image.fromarray(blurred).save(f"{output_dir}/parallel_sigma_{sigma}.png")
    
    # Save comparison
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title(f'Parallel Gaussian Blur (σ={sigma})\nTime: {timing:.4f}s')
    plt.imshow(blurred, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/parallel_comparison_sigma_{sigma}.png', dpi=150, bbox_inches='tight')
    plt.close()

def create_sigma_analysis(results):
    """Create analysis across different sigma values"""
    sigmas = [r['sigma'] for r in results]
    times = [r['time'] for r in results]
    
    # Create performance plot
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Processing time vs sigma
    plt.subplot(2, 2, 1)
    plt.plot(sigmas, times, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Sigma Values')
    plt.ylabel('Time (seconds)')
    plt.title('Parallel Processing Time vs Sigma')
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
    output_dir = "parallel_results"
    plt.savefig(f'{output_dir}/parallel_performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Parallel Performance Summary ===")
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
    print(f"Available CPU cores: {cpu_count()}")
    
    start_time = time.time()
    original_image, blurred_image = parallel_gaussian_blur_grid(image_path, sigma)
    end_time = time.time()

    print(f"Time taken for Parallel Gaussian Blur: {end_time - start_time:.4f} seconds")
    
    # Save and display results
    save_result_images(original_image, blurred_image, sigma, end_time - start_time)

if __name__ == "__main__":
    try:
        # Test multiple sigma values (matching scalability_test.py approach)
        test_multiple_sigmas()
        
        print("\n" + "="*50)
        print("For single sigma test, call main() function")
        print("For method comparison, call compare_methods_parallel()")
        print("="*50)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()