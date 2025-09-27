# Comprehensive comparison of serial, parallel, and scalability test implementations
import time
import numpy as np
from matplotlib import pyplot as plt
import os
from serial_gb import serial_gaussian_blur
from parallel_gb import parallel_gaussian_blur_grid

def compare_all_implementations():
    """Compare all three implementations: serial_gb.py, parallel_gb.py, and scalability_test.py functions"""
    image_path = '../images/lenna.png'
    sigmas = [1, 3, 5, 10, 15, 20, 30]
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    print("=== Comprehensive Implementation Comparison ===")
    print(f"Image: {image_path}")
    print(f"Testing sigma values: {sigmas}")
    
    results = []
    
    for sigma in sigmas:
        print(f"\n--- Testing σ={sigma} ---")
        
        # Test serial implementation
        start_time = time.time()
        original, serial_result = serial_gaussian_blur(image_path, sigma)
        serial_time = time.time() - start_time
        
        # Test parallel implementation
        start_time = time.time()
        _, parallel_result = parallel_gaussian_blur_grid(image_path, sigma)
        parallel_time = time.time() - start_time
        
        # Calculate accuracy
        max_diff = np.max(np.abs(serial_result.astype(float) - parallel_result.astype(float)))
        speedup = serial_time / parallel_time if parallel_time > 0 else 0
        
        results.append({
            'sigma': sigma,
            'serial_time': serial_time,
            'parallel_time': parallel_time,
            'speedup': speedup,
            'max_difference': max_diff,
            'original': original,
            'serial_result': serial_result,
            'parallel_result': parallel_result
        })
        
        print(f"Serial:     {serial_time:.4f}s")
        print(f"Parallel:   {parallel_time:.4f}s")
        print(f"Speedup:    {speedup:.2f}x")
        print(f"Max diff:   {max_diff:.1f} pixels")
    
    # Create comprehensive comparison visualization
    create_comparison_visualization(results)
    
    return results

def create_comparison_visualization(results):
    """Create comprehensive visualization comparing all implementations"""
    sigmas = [r['sigma'] for r in results]
    serial_times = [r['serial_time'] for r in results]
    parallel_times = [r['parallel_time'] for r in results]
    speedups = [r['speedup'] for r in results]
    differences = [r['max_difference'] for r in results]
    
    # Create comprehensive plot
    plt.figure(figsize=(16, 12))
    
    # Plot 1: Processing times comparison
    plt.subplot(2, 3, 1)
    plt.plot(sigmas, serial_times, 'ro-', label='Serial', linewidth=2, markersize=8)
    plt.plot(sigmas, parallel_times, 'bo-', label='Parallel', linewidth=2, markersize=8)
    plt.xlabel('Sigma Values')
    plt.ylabel('Time (seconds)')
    plt.title('Processing Time Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Speedup analysis
    plt.subplot(2, 3, 2)
    bars = plt.bar(sigmas, speedups, color=['red' if s < 1 else 'green' for s in speedups], alpha=0.7)
    plt.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='Break-even')
    plt.xlabel('Sigma Values')
    plt.ylabel('Speedup Factor')
    plt.title('Parallel Speedup Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add speedup labels
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{speedup:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Accuracy analysis
    plt.subplot(2, 3, 3)
    plt.bar(sigmas, differences, color='purple', alpha=0.7)
    plt.xlabel('Sigma Values')
    plt.ylabel('Max Pixel Difference')
    plt.title('Accuracy: Serial vs Parallel')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Plot 4-6: Sample visual results
    sample_indices = [0, len(results)//2, -1]  # First, middle, last
    for i, idx in enumerate(sample_indices):
        plt.subplot(2, 3, 4 + i)
        result = results[idx]
        
        # Create side-by-side comparison
        combined = np.hstack([result['serial_result'], result['parallel_result']])
        plt.imshow(combined, cmap='gray')
        plt.title(f'σ={result["sigma"]}: Serial | Parallel\n'
                 f'Times: {result["serial_time"]:.3f}s | {result["parallel_time"]:.3f}s')
        plt.axis('off')
        
        # Add divider line
        _, w = result['serial_result'].shape
        plt.axvline(x=w-0.5, color='red', linewidth=2)
    
    plt.tight_layout()
    
    # Create results directory
    output_dir = "comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(f'{output_dir}/comprehensive_implementation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create performance summary
    create_performance_summary(results)
    
    print(f"\n=== Visualization saved in '{output_dir}/' folder ===")

def create_performance_summary(results):
    """Create detailed performance summary"""
    sigmas = [r['sigma'] for r in results]
    serial_times = [r['serial_time'] for r in results]
    parallel_times = [r['parallel_time'] for r in results]
    speedups = [r['speedup'] for r in results]
    
    print("\n" + "="*70)
    print("COMPREHENSIVE PERFORMANCE SUMMARY")
    print("="*70)
    
    print(f"{'Sigma':>6} {'Serial':>10} {'Parallel':>10} {'Speedup':>10} {'Efficiency':>12}")
    print("-"*70)
    
    total_serial = 0
    total_parallel = 0
    
    for result in results:
        sigma = result['sigma']
        s_time = result['serial_time']
        p_time = result['parallel_time']
        speedup = result['speedup']
        efficiency = speedup / 16  # Assuming 16 cores
        
        total_serial += s_time
        total_parallel += p_time
        
        print(f"{sigma:6} {s_time:10.4f} {p_time:10.4f} {speedup:10.2f}x {efficiency:11.2f}%")
    
    print("-"*70)
    avg_serial = np.mean(serial_times)
    avg_parallel = np.mean(parallel_times)
    avg_speedup = np.mean(speedups)
    overall_speedup = total_serial / total_parallel
    
    print(f"{'AVG':6} {avg_serial:10.4f} {avg_parallel:10.4f} {avg_speedup:10.2f}x {avg_speedup/16:11.2f}%")
    print(f"{'TOTAL':6} {total_serial:10.4f} {total_parallel:10.4f} {overall_speedup:10.2f}x {overall_speedup/16:11.2f}%")
    
    print("\nKey Findings:")
    best_speedup_idx = np.argmax(speedups)
    print(f"• Best speedup: {speedups[best_speedup_idx]:.2f}x at σ={sigmas[best_speedup_idx]}")
    print(f"• Average accuracy: {np.mean([r['max_difference'] for r in results]):.1f} pixel difference")
    print(f"• Performance trend: {'Improving' if speedups[-1] > speedups[0] else 'Declining'} with higher sigma")
    
    # Find crossover point
    crossover_sigmas = [s for i, s in enumerate(sigmas) if speedups[i] >= 1.0]
    if crossover_sigmas:
        print(f"• Parallel becomes beneficial at σ ≥ {min(crossover_sigmas)}")
    else:
        print("• Parallel processing shows overhead for this image size")

if __name__ == "__main__":
    try:
        compare_all_implementations()
        
        print("\n" + "="*50)
        print("All implementations now aligned!")
        print("• serial_gb.py: Focuses on serial processing")
        print("• parallel_gb.py: Focuses on parallel processing")
        print("• scalability_test.py: Compares both approaches")
        print("• comparison.py: Comprehensive analysis")
        print("="*50)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()