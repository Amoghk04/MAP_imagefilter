# Comprehensive comparison of serial and parallel Sobel filter implementations
import time
import numpy as np
from matplotlib import pyplot as plt
import os
from PIL import Image
from serial_sobel import serial_sobel_filter
from parallel_sobel import parallel_sobel_filter_grid
from multiprocessing import cpu_count

def compare_all_implementations():
    """Compare serial and parallel implementations with detailed analysis"""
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
    
    print("=== Comprehensive Sobel Filter Comparison ===")
    print(f"Testing {len(valid_images)} images")
    print(f"CPU cores available: {cpu_count()}")
    
    results = []
    
    for image_path, image_name in valid_images:
        print(f"\n{'='*60}")
        print(f"Testing: {image_name}")
        print(f"Path: {image_path}")
        
        with Image.open(image_path) as img:
            w, h = img.size
            print(f"Size: {w}x{h} = {w*h:,} pixels")
        
        # Test serial implementation
        print("\n--- Serial Implementation ---")
        start_time = time.time()
        original, serial_mag, serial_mag_norm, _, serial_gx, serial_gy = serial_sobel_filter(image_path)
        serial_time = time.time() - start_time
        print(f"Serial time: {serial_time:.4f} seconds")
        
        # Test parallel implementation
        print("\n--- Parallel Implementation ---")
        start_time = time.time()
        _, parallel_mag, parallel_mag_norm, _, parallel_gx, parallel_gy = parallel_sobel_filter_grid(image_path)
        parallel_time = time.time() - start_time
        print(f"Parallel time: {parallel_time:.4f} seconds")
        
        # Calculate metrics
        speedup = serial_time / parallel_time if parallel_time > 0 else 0
        efficiency = (speedup / cpu_count()) * 100
        
        # Calculate accuracy
        max_mag_diff = np.max(np.abs(serial_mag - parallel_mag))
        mean_mag_diff = np.mean(np.abs(serial_mag - parallel_mag))
        max_gx_diff = np.max(np.abs(serial_gx - parallel_gx))
        max_gy_diff = np.max(np.abs(serial_gy - parallel_gy))
        
        results.append({
            'name': image_name,
            'path': image_path,
            'size': (w, h),
            'pixels': w * h,
            'serial_time': serial_time,
            'parallel_time': parallel_time,
            'speedup': speedup,
            'efficiency': efficiency,
            'max_mag_diff': max_mag_diff,
            'mean_mag_diff': mean_mag_diff,
            'max_gx_diff': max_gx_diff,
            'max_gy_diff': max_gy_diff,
            'original': original,
            'serial_mag': serial_mag,
            'serial_mag_norm': serial_mag_norm,
            'parallel_mag': parallel_mag,
            'parallel_mag_norm': parallel_mag_norm
        })
        
        print("\n--- Performance Metrics ---")
        print(f"Speedup: {speedup:.2f}x")
        print(f"Efficiency: {efficiency:.2f}%")
        print(f"Max magnitude difference: {max_mag_diff:.4f}")
        print(f"Mean magnitude difference: {mean_mag_diff:.4f}")
    
    # Create comprehensive visualizations
    create_comprehensive_visualization(results)
    create_detailed_comparison_images(results)
    generate_performance_report(results)
    
    return results

def create_comprehensive_visualization(results):
    """Create comprehensive visualization comparing all implementations"""
    n_images = len(results)
    
    # Create main comparison figure
    plt.figure(figsize=(22, 14))
    
    # Extract data for plotting
    names = [r['name'] for r in results]
    serial_times = [r['serial_time'] for r in results]
    parallel_times = [r['parallel_time'] for r in results]
    speedups = [r['speedup'] for r in results]
    efficiencies = [r['efficiency'] for r in results]
    sizes = [r['pixels'] / 1e6 for r in results]  # in megapixels
    
    # Plot 1: Processing times comparison
    ax1 = plt.subplot(3, 4, 1)
    x_pos = np.arange(len(names))
    width = 0.35
    bars1 = ax1.bar(x_pos - width/2, serial_times, width, label='Serial',
                    color='steelblue', alpha=0.8)
    bars2 = ax1.bar(x_pos + width/2, parallel_times, width, label='Parallel',
                    color='coral', alpha=0.8)
    ax1.set_xlabel('Image')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Processing Time Comparison', fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}s', ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Speedup analysis
    ax2 = plt.subplot(3, 4, 2)
    colors = ['green' if s > 1 else 'red' for s in speedups]
    bars = ax2.bar(names, speedups, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.axhline(y=1, color='black', linestyle='--', alpha=0.5, linewidth=2, label='Break-even')
    ax2.set_ylabel('Speedup Factor')
    ax2.set_title('Parallel Speedup Analysis', fontweight='bold')
    ax2.set_xticklabels(names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{speedup:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Efficiency analysis
    ax3 = plt.subplot(3, 4, 3)
    bars = ax3.bar(names, efficiencies, color='purple', alpha=0.7)
    ax3.set_ylabel('Efficiency (%)')
    ax3.set_title(f'Parallel Efficiency ({cpu_count()} cores)', fontweight='bold')
    ax3.set_xticklabels(names, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, eff in zip(bars, efficiencies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{eff:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Time vs Image Size
    ax4 = plt.subplot(3, 4, 4)
    ax4.scatter(sizes, serial_times, s=200, c='steelblue', alpha=0.6,
               edgecolors='black', linewidth=2, label='Serial', marker='o')
    ax4.scatter(sizes, parallel_times, s=200, c='coral', alpha=0.6,
               edgecolors='black', linewidth=2, label='Parallel', marker='s')
    for i, name in enumerate(names):
        ax4.annotate(name, (sizes[i], serial_times[i]), xytext=(5, 5),
                    textcoords='offset points', fontsize=9)
    ax4.set_xlabel('Image Size (Megapixels)')
    ax4.set_ylabel('Time (seconds)')
    ax4.set_title('Scalability Analysis', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plots 5-7: Original images
    for i, result in enumerate(results):
        ax = plt.subplot(3, 4, 5 + i)
        ax.imshow(result['original'], cmap='gray')
        ax.set_title(f'Original: {result["name"]}', fontsize=10)
        ax.axis('off')
    
    # Plots 9-11: Serial edge detection results
    for i, result in enumerate(results):
        ax = plt.subplot(3, 4, 9 + i)
        ax.imshow(result['serial_mag_norm'], cmap='gray')
        ax.set_title(f'Serial: {result["serial_time"]:.3f}s', fontsize=10)
        ax.axis('off')
    
    plt.suptitle('Comprehensive Sobel Filter: Serial vs Parallel Comparison',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    output_dir = "comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(f'{output_dir}/comprehensive_sobel_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n=== Comprehensive visualization saved in '{output_dir}/' folder ===")

def create_detailed_comparison_images(results):
    """Create detailed comparison images for each test case"""
    output_dir = "comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    for result in results:
        plt.figure(figsize=(20, 12))
        
        # Row 1: Original, Serial output, Parallel output
        plt.subplot(3, 4, 1)
        plt.imshow(result['original'], cmap='gray')
        plt.title('Original Image', fontsize=12, fontweight='bold')
        plt.axis('off')
        
        plt.subplot(3, 4, 2)
        plt.imshow(result['serial_mag_norm'], cmap='gray')
        plt.title(f'Serial Sobel\nTime: {result["serial_time"]:.4f}s', fontsize=12)
        plt.axis('off')
        
        plt.subplot(3, 4, 3)
        plt.imshow(result['parallel_mag_norm'], cmap='gray')
        plt.title(f'Parallel Sobel\nTime: {result["parallel_time"]:.4f}s', fontsize=12)
        plt.axis('off')
        
        plt.subplot(3, 4, 4)
        diff = np.abs(result['serial_mag'] - result['parallel_mag'])
        plt.imshow(diff, cmap='hot')
        plt.title(f'Difference Map\nMax: {result["max_mag_diff"]:.4f}\nMean: {result["mean_mag_diff"]:.4f}',
                 fontsize=12)
        plt.colorbar()
        plt.axis('off')
        
        # Row 2: Side-by-side comparisons
        plt.subplot(3, 4, 5)
        combined = np.hstack([result['serial_mag_norm'], result['parallel_mag_norm']])
        plt.imshow(combined, cmap='gray')
        plt.title('Side-by-Side: Serial | Parallel', fontsize=12, fontweight='bold')
        plt.axis('off')
        _, w = result['serial_mag_norm'].shape
        plt.axvline(x=w-0.5, color='red', linewidth=3)
        
        # Performance metrics
        plt.subplot(3, 4, 6)
        plt.axis('off')
        metrics_text = f"""
        Image: {result['name']}
        Size: {result['size'][0]}x{result['size'][1]}
        Pixels: {result['pixels']:,}
        
        Serial Time: {result['serial_time']:.4f}s
        Parallel Time: {result['parallel_time']:.4f}s
        Time Saved: {result['serial_time']-result['parallel_time']:.4f}s
        
        Speedup: {result['speedup']:.2f}x
        Efficiency: {result['efficiency']:.2f}%
        CPU Cores: {cpu_count()}
        
        Accuracy:
        Max Mag Diff: {result['max_mag_diff']:.6f}
        Mean Mag Diff: {result['mean_mag_diff']:.6f}
        """
        plt.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
                family='monospace', bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.5})
        
        # Performance bars
        plt.subplot(3, 4, 7)
        methods = ['Serial', 'Parallel']
        times = [result['serial_time'], result['parallel_time']]
        colors = ['steelblue', 'coral']
        bars = plt.bar(methods, times, color=colors, alpha=0.7)
        plt.ylabel('Time (seconds)')
        plt.title('Processing Time', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for bar, time in zip(bars, times):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{time:.4f}s', ha='center', va='bottom', fontweight='bold')
        
        # Speedup visualization
        plt.subplot(3, 4, 8)
        plt.bar(['Speedup'], [result['speedup']],
               color='green' if result['speedup'] > 1 else 'red', alpha=0.7)
        plt.axhline(y=1, color='black', linestyle='--', alpha=0.5)
        plt.ylabel('Speedup Factor')
        plt.title('Speedup Analysis', fontsize=12, fontweight='bold')
        plt.ylim(0, max(2, result['speedup'] * 1.2))
        plt.text(0, result['speedup'] + 0.05, f'{result["speedup"]:.2f}x',
                ha='center', fontsize=14, fontweight='bold')
        
        # Row 3: Raw magnitude visualizations
        plt.subplot(3, 4, 9)
        plt.imshow(result['serial_mag'], cmap='hot')
        plt.title('Serial Magnitude (Raw)', fontsize=12)
        plt.colorbar()
        plt.axis('off')
        
        plt.subplot(3, 4, 10)
        plt.imshow(result['parallel_mag'], cmap='hot')
        plt.title('Parallel Magnitude (Raw)', fontsize=12)
        plt.colorbar()
        plt.axis('off')
        
        # Histogram comparison
        plt.subplot(3, 4, 11)
        plt.hist(result['serial_mag'].flatten(), bins=50, alpha=0.5,
                label='Serial', color='steelblue')
        plt.hist(result['parallel_mag'].flatten(), bins=50, alpha=0.5,
                label='Parallel', color='coral')
        plt.xlabel('Magnitude Value')
        plt.ylabel('Frequency')
        plt.title('Magnitude Distribution', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Efficiency breakdown
        plt.subplot(3, 4, 12)
        categories = ['Speedup', 'Efficiency']
        values = [result['speedup'], result['efficiency']/10]  # Scale efficiency for visibility
        colors_bar = ['green', 'purple']
        plt.bar(categories, values, color=colors_bar, alpha=0.7)
        plt.ylabel('Value (Efficiency scaled /10)')
        plt.title('Performance Metrics', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, (cat, val) in enumerate(zip(categories, values)):
            if cat == 'Efficiency':
                plt.text(i, val, f'{result["efficiency"]:.1f}%',
                        ha='center', va='bottom', fontweight='bold')
            else:
                plt.text(i, val, f'{val:.2f}x',
                        ha='center', va='bottom', fontweight='bold')
        
        plt.suptitle(f'Detailed Analysis: {result["name"]}',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/detailed_{result["name"]}_analysis.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Detailed comparison images saved in '{output_dir}/' folder")

def generate_performance_report(results):
    """Generate a comprehensive performance report"""
    output_dir = "comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = f'{output_dir}/sobel_performance_report.txt'
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("SOBEL FILTER: SERIAL vs PARALLEL PERFORMANCE REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write("Test Configuration:\n")
        f.write(f"  CPU Cores: {cpu_count()}\n")
        f.write(f"  Number of Images: {len(results)}\n")
        f.write("  Filter Type: Sobel Edge Detection\n\n")
        
        f.write("="*80 + "\n")
        f.write("DETAILED RESULTS BY IMAGE\n")
        f.write("="*80 + "\n\n")
        
        for result in results:
            f.write(f"Image: {result['name']}\n")
            f.write(f"  Path: {result['path']}\n")
            f.write(f"  Dimensions: {result['size'][0]}x{result['size'][1]}\n")
            f.write(f"  Total Pixels: {result['pixels']:,}\n")
            f.write("\n")
            f.write(f"  Serial Processing Time:   {result['serial_time']:.6f} seconds\n")
            f.write(f"  Parallel Processing Time: {result['parallel_time']:.6f} seconds\n")
            f.write(f"  Time Saved:               {result['serial_time'] - result['parallel_time']:.6f} seconds\n")
            f.write("\n")
            f.write(f"  Speedup:      {result['speedup']:.4f}x\n")
            f.write(f"  Efficiency:   {result['efficiency']:.2f}%\n")
            f.write(f"  Throughput (Serial):   {result['pixels']/result['serial_time']/1e6:.2f} Megapixels/sec\n")
            f.write(f"  Throughput (Parallel): {result['pixels']/result['parallel_time']/1e6:.2f} Megapixels/sec\n")
            f.write("\n")
            f.write("  Accuracy:\n")
            f.write(f"    Max Magnitude Difference: {result['max_mag_diff']:.6f}\n")
            f.write(f"    Mean Magnitude Difference: {result['mean_mag_diff']:.6f}\n")
            f.write(f"    Max Gx Difference: {result['max_gx_diff']:.6f}\n")
            f.write(f"    Max Gy Difference: {result['max_gy_diff']:.6f}\n")
            f.write("\n")
            f.write("-"*80 + "\n\n")
        
        f.write("="*80 + "\n")
        f.write("SUMMARY STATISTICS\n")
        f.write("="*80 + "\n\n")
        
        avg_serial = np.mean([r['serial_time'] for r in results])
        avg_parallel = np.mean([r['parallel_time'] for r in results])
        avg_speedup = np.mean([r['speedup'] for r in results])
        avg_efficiency = np.mean([r['efficiency'] for r in results])
        
        total_serial = sum([r['serial_time'] for r in results])
        total_parallel = sum([r['parallel_time'] for r in results])
        total_speedup = total_serial / total_parallel if total_parallel > 0 else 0
        
        f.write("Average Performance:\n")
        f.write(f"  Serial Time:   {avg_serial:.6f} seconds\n")
        f.write(f"  Parallel Time: {avg_parallel:.6f} seconds\n")
        f.write(f"  Speedup:       {avg_speedup:.4f}x\n")
        f.write(f"  Efficiency:    {avg_efficiency:.2f}%\n\n")
        
        f.write("Total Processing Time:\n")
        f.write(f"  Serial:   {total_serial:.6f} seconds\n")
        f.write(f"  Parallel: {total_parallel:.6f} seconds\n")
        f.write(f"  Speedup:  {total_speedup:.4f}x\n")
        f.write(f"  Time Saved: {total_serial - total_parallel:.6f} seconds\n\n")
        
        best_speedup = max([r['speedup'] for r in results])
        best_speedup_img = [r['name'] for r in results if r['speedup'] == best_speedup][0]
        
        f.write("Best Performance:\n")
        f.write(f"  Image: {best_speedup_img}\n")
        f.write(f"  Speedup: {best_speedup:.4f}x\n\n")
        
        f.write("Key Findings:\n")
        if avg_speedup > 1.5:
            f.write(f"  ✓ Parallel processing provides {avg_speedup:.2f}x average speedup\n")
            f.write(f"  ✓ Overall efficiency of {avg_efficiency:.1f}% on {cpu_count()} cores\n")
            f.write("  ✓ Significant performance improvement for edge detection\n")
        elif avg_speedup > 1:
            f.write(f"  ~ Parallel processing provides {avg_speedup:.2f}x average speedup\n")
            f.write(f"  ~ Moderate efficiency of {avg_efficiency:.1f}% on {cpu_count()} cores\n")
        else:
            f.write("  ✗ Serial processing is faster for these image sizes\n")
            f.write("  ✗ Parallel overhead exceeds benefits\n")
        
        avg_mag_diff = np.mean([r['mean_mag_diff'] for r in results])
        f.write(f"  • Average magnitude difference: {avg_mag_diff:.6f} (excellent accuracy)\n")
        
        f.write("\n")
        f.write("="*80 + "\n")
    
    print(f"Performance report saved as '{report_path}'")
    
    # Print summary to console
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Image':<15} {'Serial (s)':>12} {'Parallel (s)':>12} {'Speedup':>10} {'Efficiency':>12}")
    print("-"*80)
    
    for result in results:
        print(f"{result['name']:<15} {result['serial_time']:12.6f} {result['parallel_time']:12.6f} "
              f"{result['speedup']:9.2f}x {result['efficiency']:11.1f}%")
    
    print("-"*80)
    print(f"{'AVERAGE':<15} {avg_serial:12.6f} {avg_parallel:12.6f} "
          f"{avg_speedup:9.2f}x {avg_efficiency:11.1f}%")
    print(f"{'TOTAL':<15} {total_serial:12.6f} {total_parallel:12.6f} "
          f"{total_speedup:9.2f}x {total_speedup/cpu_count()*100:11.1f}%")
    print("="*80)

def main():
    """Main function to run comprehensive comparison"""
    try:
        results = compare_all_implementations()
        
        if results:
            print("\n" + "="*80)
            print("COMPARISON COMPLETE!")
            print("="*80)
            print("\nGenerated outputs:")
            print("  1. comprehensive_sobel_comparison.png - Main comparison visualization")
            print("  2. detailed_*_analysis.png - Per-image detailed analysis")
            print("  3. sobel_performance_report.txt - Comprehensive performance report")
            print("\nAll files saved in 'comparison_results/' directory")
            print("="*80)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
