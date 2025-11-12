# Scalability Test for Laplacian Filter - Comparing Serial vs Parallel
import time
import numpy as np
from matplotlib import pyplot as plt
import os
from PIL import Image
from serial_laplacian import serial_laplacian_filter
from parallel_laplacian import parallel_laplacian_filter_grid
from multiprocessing import cpu_count

def run_scalability_test():
    """Run scalability test comparing serial and parallel implementations"""
    
    # Test with available images
    test_images = [
        ('../images/lenna.png', 'Lenna (512x512)'),
        ('../images/glass_ball.jpg', 'Glass Ball'),
        ('../images/banana.jpg', 'Banana'),
    ]
    
    # Filter valid images
    valid_images = []
    for path, name in test_images:
        if os.path.exists(path):
            valid_images.append((path, name))
    
    if not valid_images:
        print("Error: No test images found!")
        return
    
    print("="*80)
    print("LAPLACIAN FILTER SCALABILITY TEST")
    print("="*80)
    print(f"\nSystem Configuration:")
    print(f"  CPU Cores: {cpu_count()}")
    print(f"  Test Images: {len(valid_images)}")
    
    all_results = []
    
    for image_path, image_name in valid_images:
        print(f"\n{'='*80}")
        print(f"Testing: {image_name}")
        print(f"Path: {image_path}")
        
        # Get image dimensions
        with Image.open(image_path) as img:
            w, h = img.size
            pixels = w * h
            print(f"Size: {w}x{h} = {pixels:,} pixels")
        
        # Run multiple iterations for accuracy
        n_iterations = 3
        serial_times = []
        parallel_times = []
        
        print(f"\nRunning {n_iterations} iterations...")
        
        for i in range(n_iterations):
            # Serial test
            start = time.time()
            _, _, _ = serial_laplacian_filter(image_path)
            serial_time = time.time() - start
            serial_times.append(serial_time)
            
            # Parallel test
            start = time.time()
            _, _, _ = parallel_laplacian_filter_grid(image_path)
            parallel_time = time.time() - start
            parallel_times.append(parallel_time)
            
            print(f"  Iteration {i+1}: Serial={serial_time:.4f}s, Parallel={parallel_time:.4f}s")
        
        # Calculate statistics
        avg_serial = np.mean(serial_times)
        avg_parallel = np.mean(parallel_times)
        std_serial = np.std(serial_times)
        std_parallel = np.std(parallel_times)
        speedup = avg_serial / avg_parallel if avg_parallel > 0 else 0
        efficiency = (speedup / cpu_count()) * 100
        
        result = {
            'name': image_name,
            'path': image_path,
            'size': (w, h),
            'pixels': pixels,
            'serial_times': serial_times,
            'parallel_times': parallel_times,
            'avg_serial': avg_serial,
            'avg_parallel': avg_parallel,
            'std_serial': std_serial,
            'std_parallel': std_parallel,
            'speedup': speedup,
            'efficiency': efficiency
        }
        
        all_results.append(result)
        
        print(f"\nResults:")
        print(f"  Serial:   {avg_serial:.6f}s ± {std_serial:.6f}s")
        print(f"  Parallel: {avg_parallel:.6f}s ± {std_parallel:.6f}s")
        print(f"  Speedup:  {speedup:.4f}x")
        print(f"  Efficiency: {efficiency:.2f}%")
    
    # Create visualizations
    create_scalability_plots(all_results)
    generate_scalability_report(all_results)
    
    return all_results

def create_scalability_plots(results):
    """Create comprehensive scalability analysis plots"""
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    n_images = len(results)
    
    # Main scalability figure
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Laplacian Filter Scalability Analysis', fontsize=16, fontweight='bold')
    
    # Extract data
    names = [r['name'] for r in results]
    pixels = [r['pixels'] / 1e6 for r in results]  # Convert to megapixels
    avg_serials = [r['avg_serial'] for r in results]
    avg_parallels = [r['avg_parallel'] for r in results]
    speedups = [r['speedup'] for r in results]
    efficiencies = [r['efficiency'] for r in results]
    
    # Plot 1: Average processing times with error bars
    ax1 = plt.subplot(2, 3, 1)
    x_pos = np.arange(len(names))
    width = 0.35
    
    serial_bars = ax1.bar(x_pos - width/2, avg_serials, width, 
                          yerr=[r['std_serial'] for r in results],
                          label='Serial', color='steelblue', alpha=0.8, capsize=5)
    parallel_bars = ax1.bar(x_pos + width/2, avg_parallels, width,
                            yerr=[r['std_parallel'] for r in results],
                            label='Parallel', color='coral', alpha=0.8, capsize=5)
    
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Average Processing Time (with std dev)')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Speedup analysis
    ax2 = plt.subplot(2, 3, 2)
    colors = ['green' if s > 1 else 'red' for s in speedups]
    bars = ax2.bar(names, speedups, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax2.axhline(y=1, color='black', linestyle='--', linewidth=2, label='Break-even')
    ax2.set_ylabel('Speedup Factor')
    ax2.set_title('Parallel Speedup')
    ax2.set_xticklabels(names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{speedup:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Parallel efficiency
    ax3 = plt.subplot(2, 3, 3)
    bars = ax3.bar(names, efficiencies, color='purple', alpha=0.7)
    ax3.set_ylabel('Efficiency (%)')
    ax3.set_title(f'Parallel Efficiency ({cpu_count()} cores)')
    ax3.set_xticklabels(names, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, eff in zip(bars, efficiencies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{eff:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Time vs Image Size (Scalability)
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(pixels, avg_serials, 'o-', linewidth=2, markersize=10, 
            label='Serial', color='steelblue')
    ax4.plot(pixels, avg_parallels, 's-', linewidth=2, markersize=10,
            label='Parallel', color='coral')
    ax4.set_xlabel('Image Size (Megapixels)')
    ax4.set_ylabel('Time (seconds)')
    ax4.set_title('Scalability: Time vs Image Size')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    for i, name in enumerate(names):
        ax4.annotate(name, (pixels[i], avg_serials[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    # Plot 5: Throughput comparison
    ax5 = plt.subplot(2, 3, 5)
    serial_throughput = [r['pixels']/r['avg_serial']/1e6 for r in results]
    parallel_throughput = [r['pixels']/r['avg_parallel']/1e6 for r in results]
    
    x_pos = np.arange(len(names))
    width = 0.35
    ax5.bar(x_pos - width/2, serial_throughput, width, 
           label='Serial', color='steelblue', alpha=0.8)
    ax5.bar(x_pos + width/2, parallel_throughput, width,
           label='Parallel', color='coral', alpha=0.8)
    ax5.set_ylabel('Throughput (Megapixels/sec)')
    ax5.set_title('Processing Throughput')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(names, rotation=45, ha='right')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Plot 6: Iteration consistency
    ax6 = plt.subplot(2, 3, 6)
    for i, result in enumerate(results):
        iterations = list(range(1, len(result['serial_times']) + 1))
        ax6.plot(iterations, result['serial_times'], 'o-', 
                label=f"{result['name']} (Serial)", alpha=0.7)
        ax6.plot(iterations, result['parallel_times'], 's-',
                label=f"{result['name']} (Parallel)", alpha=0.7)
    ax6.set_xlabel('Iteration')
    ax6.set_ylabel('Time (seconds)')
    ax6.set_title('Iteration-to-Iteration Consistency')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/scalability_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nScalability plots saved in '{output_dir}/' directory")

def generate_scalability_report(results):
    """Generate detailed scalability report"""
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = f'{output_dir}/scalability_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("LAPLACIAN FILTER SCALABILITY REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"System Configuration:\n")
        f.write(f"  CPU Cores: {cpu_count()}\n")
        f.write(f"  Number of Test Images: {len(results)}\n")
        f.write(f"  Iterations per Test: {len(results[0]['serial_times'])}\n\n")
        
        f.write("="*80 + "\n")
        f.write("DETAILED RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for result in results:
            f.write(f"Image: {result['name']}\n")
            f.write(f"  Dimensions: {result['size'][0]}x{result['size'][1]}\n")
            f.write(f"  Pixels: {result['pixels']:,} ({result['pixels']/1e6:.2f} MP)\n\n")
            
            f.write(f"  Serial Processing:\n")
            f.write(f"    Average Time: {result['avg_serial']:.6f} seconds\n")
            f.write(f"    Std Deviation: {result['std_serial']:.6f} seconds\n")
            f.write(f"    Throughput: {result['pixels']/result['avg_serial']/1e6:.2f} MP/sec\n")
            f.write(f"    Individual Times: {[f'{t:.6f}' for t in result['serial_times']]}\n\n")
            
            f.write(f"  Parallel Processing:\n")
            f.write(f"    Average Time: {result['avg_parallel']:.6f} seconds\n")
            f.write(f"    Std Deviation: {result['std_parallel']:.6f} seconds\n")
            f.write(f"    Throughput: {result['pixels']/result['avg_parallel']/1e6:.2f} MP/sec\n")
            f.write(f"    Individual Times: {[f'{t:.6f}' for t in result['parallel_times']]}\n\n")
            
            f.write(f"  Performance Metrics:\n")
            f.write(f"    Speedup: {result['speedup']:.4f}x\n")
            f.write(f"    Efficiency: {result['efficiency']:.2f}%\n")
            f.write(f"    Time Saved: {result['avg_serial'] - result['avg_parallel']:.6f} seconds\n")
            f.write(f"    Improvement: {((result['avg_serial'] - result['avg_parallel'])/result['avg_serial']*100):.2f}%\n")
            f.write("\n" + "-"*80 + "\n\n")
        
        f.write("="*80 + "\n")
        f.write("SUMMARY STATISTICS\n")
        f.write("="*80 + "\n\n")
        
        avg_speedup = np.mean([r['speedup'] for r in results])
        avg_efficiency = np.mean([r['efficiency'] for r in results])
        best_speedup = max([r['speedup'] for r in results])
        best_image = [r['name'] for r in results if r['speedup'] == best_speedup][0]
        
        f.write(f"Overall Performance:\n")
        f.write(f"  Average Speedup: {avg_speedup:.4f}x\n")
        f.write(f"  Average Efficiency: {avg_efficiency:.2f}%\n")
        f.write(f"  Best Speedup: {best_speedup:.4f}x ({best_image})\n\n")
        
        f.write(f"Conclusions:\n")
        if avg_speedup > 1.2:
            f.write(f"  ✓ Parallel implementation shows significant performance improvement\n")
            f.write(f"  ✓ Average speedup of {avg_speedup:.2f}x justifies parallel approach\n")
        elif avg_speedup > 1.0:
            f.write(f"  ~ Parallel implementation shows modest performance improvement\n")
            f.write(f"  ~ Speedup of {avg_speedup:.2f}x may be worthwhile for larger images\n")
        else:
            f.write(f"  ✗ Serial implementation outperforms parallel for these image sizes\n")
            f.write(f"  ✗ Parallel overhead exceeds benefits\n")
        
        if avg_efficiency > 50:
            f.write(f"  ✓ Good parallel efficiency ({avg_efficiency:.1f}%) on {cpu_count()} cores\n")
        elif avg_efficiency > 25:
            f.write(f"  ~ Moderate parallel efficiency ({avg_efficiency:.1f}%) - room for optimization\n")
        else:
            f.write(f"  ✗ Low parallel efficiency ({avg_efficiency:.1f}%) - significant overhead\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"Scalability report saved as '{report_path}'")
    
    # Console summary
    print("\n" + "="*80)
    print("SCALABILITY TEST SUMMARY")
    print("="*80)
    print(f"{'Image':<25} {'Serial (s)':>12} {'Parallel (s)':>12} {'Speedup':>10} {'Efficiency':>12}")
    print("-"*80)
    
    for result in results:
        print(f"{result['name']:<25} {result['avg_serial']:12.6f} {result['avg_parallel']:12.6f} "
              f"{result['speedup']:9.2f}x {result['efficiency']:11.1f}%")
    
    print("="*80)

def main():
    """Main function to run scalability test"""
    try:
        print("\nStarting Laplacian Filter Scalability Test...\n")
        results = run_scalability_test()
        
        if results:
            print("\n" + "="*80)
            print("SCALABILITY TEST COMPLETE!")
            print("="*80)
            print("\nGenerated outputs:")
            print("  1. scalability_analysis.png - Comprehensive scalability plots")
            print("  2. scalability_report.txt - Detailed performance report")
            print("\nAll files saved in 'scalability_results/' directory")
            print("="*80)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
