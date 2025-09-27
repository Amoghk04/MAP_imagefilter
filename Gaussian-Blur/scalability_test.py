# Scalability Test for Gaussian Blur - Serial vs Parallel
import numpy as np
import time
import os
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
from multiprocessing import Pool, cpu_count
from functools import partial

def serial_gaussian_blur(image_path, sigma):
    """Serial implementation"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    blurred_image = gaussian_filter(image_np, sigma=sigma)
    return image_np, blurred_image

def apply_gaussian_blur_chunk(image_chunk, sigma):
    """Apply Gaussian blur to a single chunk"""
    return gaussian_filter(image_chunk, sigma=sigma)

def parallel_gaussian_blur_grid(image_path, sigma):
    """Grid-based parallel implementation"""
    image = Image.open(image_path).convert('L')
    image_np = np.array(image)
    
    # Adaptive grid sizing based on image size and available cores
    total_cores = cpu_count()
    h, w = image_np.shape
    
    # Determine grid size based on image dimensions
    if h * w > 1000000:  # > 1M pixels
        grid_rows = min(4, total_cores // 2)
        grid_cols = min(4, total_cores // 2)
    elif h * w > 100000:  # > 100K pixels
        grid_rows = 2
        grid_cols = 2
    else:  # Small images
        grid_rows = 1
        grid_cols = 1
    
    # Split image into grid
    row_splits = np.array_split(image_np, grid_rows, axis=0)
    chunks = []
    chunk_positions = []
    
    for i, row_chunk in enumerate(row_splits):
        col_chunks = np.array_split(row_chunk, grid_cols, axis=1)
        for j, chunk in enumerate(col_chunks):
            chunks.append(chunk)
            chunk_positions.append((i, j))
    
    # Process chunks in parallel
    with Pool(processes=min(len(chunks), total_cores)) as pool:
        blur_func = partial(apply_gaussian_blur_chunk, sigma=sigma)
        blurred_chunks = pool.map(blur_func, chunks)
    
    # Reconstruct image from chunks
    reconstructed_rows = []
    chunks_per_row = grid_cols
    
    for i in range(grid_rows):
        start_idx = i * chunks_per_row
        end_idx = start_idx + chunks_per_row
        row_chunks = blurred_chunks[start_idx:end_idx]
        reconstructed_row = np.hstack(row_chunks)
        reconstructed_rows.append(reconstructed_row)
    
    blurred_image = np.vstack(reconstructed_rows)
    return image_np, blurred_image

def save_comparison_images(original, serial_result, parallel_result, sigma, serial_time, parallel_time):
    """Save comparison images for analysis"""
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual images
    Image.fromarray(original).save(f"{output_dir}/original.png")
    Image.fromarray(serial_result).save(f"{output_dir}/serial_sigma_{sigma}.png")
    Image.fromarray(parallel_result).save(f"{output_dir}/parallel_sigma_{sigma}.png")
    
    # Create comparison visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(original, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(serial_result, cmap='gray')
    plt.title(f'Serial Gaussian Blur (σ={sigma})\nTime: {serial_time:.4f}s')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(parallel_result, cmap='gray')
    plt.title(f'Parallel Gaussian Blur (σ={sigma})\nTime: {parallel_time:.4f}s')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comparison_sigma_{sigma}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Calculate and visualize difference if significant
    diff = np.abs(serial_result.astype(float) - parallel_result.astype(float))
    max_diff = np.max(diff)
    
    if max_diff > 1:  # Only create diff visualization if difference is significant
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(diff, cmap='hot')
        plt.title(f'Pixel Difference (Max: {max_diff:.1f})')
        plt.colorbar()
        
        plt.subplot(1, 2, 2)
        plt.hist(diff.flatten(), bins=50, alpha=0.7)
        plt.xlabel('Pixel Difference')
        plt.ylabel('Frequency')
        plt.title('Difference Distribution')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/difference_sigma_{sigma}.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Images saved in '{output_dir}/' (max difference: {max_diff:.2f})")
    else:
        print(f"  Images saved in '{output_dir}/' (identical results!)")
    
    return output_dir, max_diff

def test_gaussian_blur_scalability():
    """Test scalability of serial vs parallel Gaussian blur"""
    image_path = '../images/lenna.png'
    sigmas = [1, 3, 5, 10, 15, 20, 30]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print("=== Gaussian Blur Scalability Test ===")
    print(f"Image: {image_path}")
    print(f"Testing sigma values: {sigmas}")
    
    # Get image info
    with Image.open(image_path) as img:
        w, h = img.size
        print(f"Image size: {w}x{h} = {w*h:,} pixels")
    
    print(f"Available CPU cores: {cpu_count()}")
    
    results = []
    
    for sigma in sigmas:
        print(f"\n--- Testing σ={sigma} ---")
        
        # Test serial implementation
        print("Running serial implementation...")
        start_time = time.time()
        original_image, serial_result = serial_gaussian_blur(image_path, sigma)
        serial_time = time.time() - start_time
        
        # Test parallel implementation  
        print("Running parallel implementation...")
        start_time = time.time()
        _, parallel_result = parallel_gaussian_blur_grid(image_path, sigma)
        parallel_time = time.time() - start_time
        
        # Calculate performance metrics
        speedup = serial_time / parallel_time if parallel_time > 0 else 0
        efficiency = speedup / cpu_count() * 100
        
        print(f"Serial time:     {serial_time:.4f}s")
        print(f"Parallel time:   {parallel_time:.4f}s") 
        print(f"Speedup:         {speedup:.2f}x")
        print(f"Efficiency:      {efficiency:.1f}%")
        
        # Save comparison images and get difference info
        output_dir, max_diff = save_comparison_images(
            original_image, serial_result, parallel_result, 
            sigma, serial_time, parallel_time
        )
        
        # Store results
        results.append({
            'sigma': sigma,
            'serial_time': serial_time,
            'parallel_time': parallel_time,
            'speedup': speedup,
            'efficiency': efficiency,
            'max_difference': max_diff,
            'serial_result': serial_result,
            'parallel_result': parallel_result,
            'output_dir': output_dir
        })
    
    # Create comprehensive analysis
    create_performance_analysis(results)
    create_scalability_analysis(results)
    
    return results

def create_performance_analysis(results):
    """Create comprehensive performance analysis"""
    sigmas = [r['sigma'] for r in results]
    serial_times = [r['serial_time'] for r in results]
    parallel_times = [r['parallel_time'] for r in results]
    speedups = [r['speedup'] for r in results]
    efficiencies = [r['efficiency'] for r in results]
    differences = [r['max_difference'] for r in results]
    
    # Create comprehensive analysis plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Gaussian Blur Performance Analysis: Serial vs Parallel', fontsize=16)
    
    # Plot 1: Processing times
    axes[0, 0].plot(sigmas, serial_times, 'ro-', label='Serial', linewidth=2, markersize=8)
    axes[0, 0].plot(sigmas, parallel_times, 'bo-', label='Parallel', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Sigma Values')
    axes[0, 0].set_ylabel('Time (seconds)')
    axes[0, 0].set_title('Processing Time Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Speedup analysis
    colors = ['red' if s < 1 else 'green' for s in speedups]
    bars = axes[0, 1].bar(sigmas, speedups, color=colors, alpha=0.7)
    axes[0, 1].axhline(y=1, color='black', linestyle='--', alpha=0.5, label='Break-even')
    axes[0, 1].set_xlabel('Sigma Values')
    axes[0, 1].set_ylabel('Speedup Factor')
    axes[0, 1].set_title('Parallel Speedup Analysis')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Add speedup labels
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                       f'{speedup:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Efficiency analysis
    axes[0, 2].plot(sigmas, efficiencies, 'go-', linewidth=2, markersize=8)
    axes[0, 2].set_xlabel('Sigma Values')
    axes[0, 2].set_ylabel('Efficiency (%)')
    axes[0, 2].set_title('Parallel Efficiency')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Accuracy analysis
    axes[1, 0].bar(sigmas, differences, color='purple', alpha=0.7)
    axes[1, 0].set_xlabel('Sigma Values')
    axes[1, 0].set_ylabel('Max Pixel Difference')
    axes[1, 0].set_title('Accuracy: Serial vs Parallel')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Plot 5-6: Sample visual results
    sample_indices = [0, -1]  # First and last
    for i, idx in enumerate(sample_indices):
        ax = axes[1, 1 + i]
        result = results[idx]
        
        # Create side-by-side comparison
        combined = np.hstack([result['serial_result'], result['parallel_result']])
        ax.imshow(combined, cmap='gray')
        ax.set_title(f'σ={result["sigma"]}: Serial | Parallel\n'
                    f'Speedup: {result["speedup"]:.2f}x')
        ax.axis('off')
        
        # Add divider line
        _, w = result['serial_result'].shape
        ax.axvline(x=w-0.5, color='red', linewidth=2)
    
    plt.tight_layout()
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f'{output_dir}/lenna_performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Performance Analysis Summary ===")
    avg_speedup = np.mean(speedups)
    best_speedup = max(speedups)
    best_sigma = sigmas[speedups.index(best_speedup)]
    
    print(f"Average speedup: {avg_speedup:.2f}x")
    print(f"Best speedup: {best_speedup:.2f}x at σ={best_sigma}")
    print(f"Average efficiency: {np.mean(efficiencies):.1f}%")
    print(f"Average accuracy: {np.mean(differences):.1f} pixel difference")

def create_scalability_analysis(results):
    """Create scalability-focused analysis"""
    sigmas = [r['sigma'] for r in results]
    speedups = [r['speedup'] for r in results]
    efficiencies = [r['efficiency'] for r in results]
    
    # Create scalability heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Scalability Analysis Heatmaps', fontsize=14)
    
    # Speedup heatmap
    speedup_data = np.array(speedups).reshape(1, -1)
    im1 = axes[0].imshow(speedup_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=2)
    axes[0].set_title('Speedup Factor')
    axes[0].set_xlabel('Sigma Values')
    axes[0].set_xticks(range(len(sigmas)))
    axes[0].set_xticklabels(sigmas)
    axes[0].set_yticks([])
    
    # Add speedup values as text
    for i, speedup in enumerate(speedups):
        axes[0].text(i, 0, f'{speedup:.2f}x', ha='center', va='center', 
                    color='white' if speedup < 1 else 'black', fontweight='bold')
    
    plt.colorbar(im1, ax=axes[0])
    
    # Efficiency heatmap  
    efficiency_data = np.array(efficiencies).reshape(1, -1)
    im2 = axes[1].imshow(efficiency_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=20)
    axes[1].set_title('Efficiency (%)')
    axes[1].set_xlabel('Sigma Values')
    axes[1].set_xticks(range(len(sigmas)))
    axes[1].set_xticklabels(sigmas)
    axes[1].set_yticks([])
    
    # Add efficiency values as text
    for i, eff in enumerate(efficiencies):
        axes[1].text(i, 0, f'{eff:.1f}%', ha='center', va='center',
                    color='white' if eff < 10 else 'black', fontweight='bold')
    
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f'{output_dir}/lenna_scalability_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Scalability analysis saved in '{output_dir}/' folder")

if __name__ == "__main__":
    try:
        results = test_gaussian_blur_scalability()
        
        print("\n" + "="*60)
        print("Scalability test completed successfully!")
        print("Check 'scalability_results/' folder for detailed analysis")
        print("="*60)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()