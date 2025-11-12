#!/usr/bin/env python3
"""
Multi-thread Scalability Test for Laplacian Filter
Tests with 2, 4, 8, 16, 24, 32 threads to demonstrate context switching overhead
"""

import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image
from multiprocessing import Pool, cpu_count

# Copy the core functions from parallel_laplacian.py
def laplacian_naive(image, diagonal=False, mode="reflect"):
    """Naive loop-based Laplacian filter"""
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
    """Apply Laplacian to chunk"""
    return laplacian_naive(image_chunk, diagonal=False, mode="reflect")

def normalize_laplacian(laplacian_image, percentiles=(1.0, 99.0), gamma=0.8):
    """Normalize for visualization"""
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
    """Split image into grid with overlap"""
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

def parallel_laplacian_with_threads(image_np, n_threads):
    """
    Apply Laplacian with specific number of threads
    
    Args:
        image_np: Input image array
        n_threads: Number of threads to use
    
    Returns:
        laplacian_image, laplacian_normalized
    """
    h, w = image_np.shape
    
    # Calculate grid based on thread count
    grid_rows = max(1, int(np.sqrt(n_threads)))
    grid_cols = max(1, n_threads // grid_rows)
    
    chunks, cores, trims = split_image_grid_with_overlap(
        image_np, (grid_rows, grid_cols), overlap=1
    )
    
    # Process with specified threads
    if n_threads == 1 or len(chunks) == 1:
        laplacian_chunks = [apply_laplacian_chunk(chunks[0])]
    else:
        with Pool(processes=n_threads) as pool:
            laplacian_chunks = pool.map(apply_laplacian_chunk, chunks)
    
    # Reconstruct
    laplacian_image = np.zeros((h, w), dtype=np.float64)
    for processed, core, trim in zip(laplacian_chunks, cores, trims):
        sh, eh, sw, ew = core
        top, bot, left, right = trim
        cropped = processed[
            top: processed.shape[0]-bot if bot else None,
            left: processed.shape[1]-right if right else None
        ]
        laplacian_image[sh:eh, sw:ew] = cropped
    
    laplacian_normalized = normalize_laplacian(laplacian_image)
    return laplacian_image, laplacian_normalized

def test_thread_scalability(image_path, thread_counts, n_runs=3):
    """
    Test performance with different thread counts
    
    Args:
        image_path: Path to image
        thread_counts: List of thread counts [2, 4, 8, 16, 24, 32]
        n_runs: Runs per configuration
    
    Returns:
        results dict
    """
    # Load image
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    h, w = image_np.shape
    
    print(f"\nImage: {image_path}")
    print(f"Size: {w}x{h} = {w*h:,} pixels")
    print(f"CPU cores: {cpu_count()}")
    print(f"Testing: {thread_counts}")
    print(f"Runs: {n_runs}\n")
    
    results = {
        'thread_counts': [],
        'mean_times': [],
        'std_times': [],
        'min_times': [],
        'max_times': [],
        'speedups': [],
        'efficiencies': [],
        'all_runs': []
    }
    
    for n_threads in thread_counts:
        print(f"Testing {n_threads} threads...")
        times = []
        
        for run in range(n_runs):
            start = time.time()
            _, _ = parallel_laplacian_with_threads(image_np, n_threads)
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"  Run {run+1}: {elapsed:.4f}s")
        
        mean_t = np.mean(times)
        std_t = np.std(times)
        min_t = np.min(times)
        max_t = np.max(times)
        
        results['thread_counts'].append(n_threads)
        results['mean_times'].append(mean_t)
        results['std_times'].append(std_t)
        results['min_times'].append(min_t)
        results['max_times'].append(max_t)
        results['all_runs'].append(times)
        
        print(f"  Mean: {mean_t:.4f}s ± {std_t:.4f}s\n")
    
    # Calculate speedups relative to 2 threads (baseline)
    baseline = results['mean_times'][0]
    for n_threads, mean_t in zip(results['thread_counts'], results['mean_times']):
        speedup = baseline / mean_t
        efficiency = (speedup / n_threads) * 100
        results['speedups'].append(speedup)
        results['efficiencies'].append(efficiency)
    
    return results, image_np

def create_visualization(results, image_name, image_np):
    """Create comprehensive visualization"""
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(24, 16))
    
    threads = results['thread_counts']
    times = results['mean_times']
    stds = results['std_times']
    speedups = results['speedups']
    efficiencies = results['efficiencies']
    
    # Find optimal and degradation points
    optimal_idx = np.argmax(speedups)
    optimal_threads = threads[optimal_idx]
    
    degradation_idx = None
    for i in range(1, len(speedups)):
        if speedups[i] < speedups[i-1]:
            degradation_idx = i
            break
    
    # === Plot 1: Processing Time ===
    ax1 = plt.subplot(3, 4, 1)
    ax1.errorbar(threads, times, yerr=stds, marker='o', markersize=12,
                 capsize=6, capthick=2, linewidth=3, color='steelblue')
    ax1.axvline(optimal_threads, color='green', linestyle='--', linewidth=2.5,
                label=f'Optimal: {optimal_threads}')
    if degradation_idx:
        ax1.axvline(threads[degradation_idx], color='red', linestyle='--', 
                    linewidth=2.5, label=f'Degradation: {threads[degradation_idx]}')
        ax1.axvspan(threads[degradation_idx], threads[-1], alpha=0.15, color='red')
    ax1.set_xlabel('Number of Threads', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Processing Time (s)', fontsize=13, fontweight='bold')
    ax1.set_title('Processing Time vs Threads\n(Context Switching Impact)', 
                  fontsize=15, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=11)
    ax1.set_xticks(threads)
    
    # === Plot 2: Speedup ===
    ax2 = plt.subplot(3, 4, 2)
    ax2.plot(threads, speedups, marker='o', markersize=12, linewidth=3,
             color='coral', label='Actual Speedup')
    ideal = [t / threads[0] for t in threads]
    ax2.plot(threads, ideal, linestyle='--', linewidth=2.5, color='gray',
             alpha=0.6, label='Ideal Linear')
    ax2.axvline(optimal_threads, color='green', linestyle='--', linewidth=2.5)
    if degradation_idx:
        ax2.axvline(threads[degradation_idx], color='red', linestyle='--', linewidth=2.5)
        ax2.axvspan(threads[degradation_idx], threads[-1], alpha=0.15, color='red')
    ax2.set_xlabel('Number of Threads', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Speedup Factor', fontsize=13, fontweight='bold')
    ax2.set_title('Speedup Analysis\n(Actual vs Ideal)', fontsize=15, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=11)
    ax2.set_xticks(threads)
    
    # === Plot 3: Efficiency ===
    ax3 = plt.subplot(3, 4, 3)
    colors = ['green' if e >= 50 else 'orange' if e >= 25 else 'red' for e in efficiencies]
    bars = ax3.bar(threads, efficiencies, color=colors, alpha=0.7, 
                   edgecolor='black', linewidth=2)
    ax3.axhline(100, color='gray', linestyle='--', linewidth=2, alpha=0.5)
    ax3.axhline(50, color='orange', linestyle=':', linewidth=2, alpha=0.5)
    if degradation_idx:
        ax3.axvspan(threads[degradation_idx]-0.5, threads[-1]+0.5, 
                    alpha=0.15, color='red')
    ax3.set_xlabel('Number of Threads', fontsize=13, fontweight='bold')
    ax3.set_ylabel('Efficiency (%)', fontsize=13, fontweight='bold')
    ax3.set_title('Parallel Efficiency\n(Lower = More Overhead)', 
                  fontsize=15, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax3.set_xticks(threads)
    
    for bar, eff in zip(bars, efficiencies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{eff:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # === Plot 4: Throughput ===
    ax4 = plt.subplot(3, 4, 4)
    h, w = image_np.shape
    throughput = [h * w / (t * 1e6) for t in times]
    ax4.plot(threads, throughput, marker='s', markersize=12, linewidth=3, color='purple')
    ax4.axvline(optimal_threads, color='green', linestyle='--', linewidth=2.5)
    if degradation_idx:
        ax4.axvline(threads[degradation_idx], color='red', linestyle='--', linewidth=2.5)
        ax4.axvspan(threads[degradation_idx], threads[-1], alpha=0.15, color='red')
    ax4.set_xlabel('Number of Threads', fontsize=13, fontweight='bold')
    ax4.set_ylabel('Throughput (Mpixels/s)', fontsize=13, fontweight='bold')
    ax4.set_title('Processing Throughput\n(Higher = Better)', fontsize=15, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.set_xticks(threads)
    
    # === Plot 5: Original Image ===
    ax5 = plt.subplot(3, 4, 5)
    ax5.imshow(image_np, cmap='gray')
    ax5.set_title(f'{image_name}\n{w}x{h} = {h*w:,} pixels', 
                  fontsize=13, fontweight='bold')
    ax5.axis('off')
    
    # === Plot 6: Summary Stats ===
    ax6 = plt.subplot(3, 4, 6)
    ax6.axis('off')
    summary = f"""
    ═══ SUMMARY ═══
    
    Image: {image_name}
    CPU Cores: {cpu_count()}
    
    ✓ OPTIMAL:
      Threads: {optimal_threads}
      Time: {times[optimal_idx]:.4f}s
      Speedup: {speedups[optimal_idx]:.2f}x
      Efficiency: {efficiencies[optimal_idx]:.1f}%
    
    Baseline ({threads[0]} threads):
      Time: {times[0]:.4f}s
    
    Maximum ({threads[-1]} threads):
      Time: {times[-1]:.4f}s
      Speedup: {speedups[-1]:.2f}x
      Efficiency: {efficiencies[-1]:.1f}%
    """
    
    if degradation_idx:
        summary += f"""
    ⚠ DEGRADATION:
      At: {threads[degradation_idx]} threads
      Loss: {speedups[degradation_idx-1]-speedups[degradation_idx]:.2f}x
      Cause: Context switching
    """
    
    ax6.text(0.1, 0.5, summary, fontsize=11, family='monospace',
             verticalalignment='center',
             bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8})
    
    # === Plot 7: Speedup Bars ===
    ax7 = plt.subplot(3, 4, 7)
    x_pos = np.arange(len(threads))
    width = 0.4
    ax7.bar(x_pos - width/2, speedups, width, label='Actual', 
            color='coral', alpha=0.8)
    ax7.bar(x_pos + width/2, ideal, width, label='Ideal',
            color='lightgray', alpha=0.6)
    ax7.set_xlabel('Threads', fontsize=12, fontweight='bold')
    ax7.set_ylabel('Speedup', fontsize=12, fontweight='bold')
    ax7.set_title('Actual vs Ideal Speedup', fontsize=14, fontweight='bold')
    ax7.set_xticks(x_pos)
    ax7.set_xticklabels(threads)
    ax7.legend(fontsize=10)
    ax7.grid(True, alpha=0.3, axis='y')
    
    # === Plot 8: Context Switching Zone ===
    ax8 = plt.subplot(3, 4, 8)
    if degradation_idx:
        degrad_threads = threads[degradation_idx:]
        degrad_speedups = speedups[degradation_idx:]
        optimal_speedup = speedups[degradation_idx-1]
        losses = [(optimal_speedup - s) for s in degrad_speedups]
        
        ax8.bar(degrad_threads, losses, color='red', alpha=0.7)
        ax8.set_xlabel('Threads (Degraded Zone)', fontsize=12, fontweight='bold')
        ax8.set_ylabel('Speedup Loss', fontsize=12, fontweight='bold')
        ax8.set_title('Context Switching Overhead\n(Performance Loss)', 
                      fontsize=14, fontweight='bold')
        ax8.grid(True, alpha=0.3, axis='y')
        ax8.set_xticks(degrad_threads)
    else:
        ax8.text(0.5, 0.5, 'No degradation\ndetected', ha='center', va='center',
                fontsize=14, fontweight='bold')
        ax8.axis('off')
    
    # === Plots 9-12: Individual Thread Results ===
    for idx in range(min(4, len(threads))):
        ax = plt.subplot(3, 4, 9 + idx)
        t_count = threads[idx]
        runs = results['all_runs'][idx]
        
        # Mean bar
        ax.bar([0], [times[idx]], width=0.5, color='steelblue', alpha=0.6)
        
        # Individual runs
        for run_time in runs:
            ax.scatter([0], [run_time], color='red', s=150, zorder=5, alpha=0.9)
        
        # Error bars
        ax.errorbar([0], [times[idx]], yerr=[stds[idx]], fmt='none',
                   capsize=12, capthick=3, color='black', linewidth=2.5)
        
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([])
        ax.set_ylabel('Time (s)', fontsize=11)
        
        title_color = 'green' if idx == optimal_idx else \
                     'red' if (degradation_idx and idx >= degradation_idx) else 'black'
        
        ax.set_title(f'{t_count} Threads\n{times[idx]:.4f}s\nSpeedup: {speedups[idx]:.2f}x',
                    fontsize=12, fontweight='bold', color=title_color)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Laplacian Filter: Multi-Thread Scalability Analysis\n'
                 f'{image_name} - Context Switching Impact Demonstration',
                 fontsize=20, fontweight='bold')
    plt.tight_layout()
    
    filename = f'{output_dir}/multithread_scalability_{image_name.replace(" ", "_")}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {filename}")

def generate_report(results, image_name, image_path):
    """Generate text report"""
    output_dir = "scalability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f'{output_dir}/multithread_report_{image_name.replace(" ", "_")}.txt'
    
    with open(filename, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"LAPLACIAN FILTER: MULTI-THREAD SCALABILITY ANALYSIS\n")
        f.write(f"Image: {image_name}\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Image Path: {image_path}\n")
        f.write(f"CPU Cores: {cpu_count()}\n")
        f.write(f"Threads Tested: {results['thread_counts']}\n")
        f.write(f"Runs per Config: {len(results['all_runs'][0])}\n\n")
        
        f.write("="*80 + "\n")
        f.write("RESULTS\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"{'Threads':<10} {'Time (s)':<15} {'Std Dev':<15} {'Speedup':<12} {'Efficiency':<12}\n")
        f.write("-"*80 + "\n")
        
        for i, t in enumerate(results['thread_counts']):
            f.write(f"{t:<10} {results['mean_times'][i]:<15.6f} "
                   f"{results['std_times'][i]:<15.6f} "
                   f"{results['speedups'][i]:<12.2f} "
                   f"{results['efficiencies'][i]:<12.2f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        optimal_idx = np.argmax(results['speedups'])
        f.write(f"OPTIMAL: {results['thread_counts'][optimal_idx]} threads\n")
        f.write(f"  Time: {results['mean_times'][optimal_idx]:.6f}s\n")
        f.write(f"  Speedup: {results['speedups'][optimal_idx]:.4f}x\n")
        f.write(f"  Efficiency: {results['efficiencies'][optimal_idx]:.2f}%\n\n")
        
        # Check degradation
        for i in range(1, len(results['speedups'])):
            if results['speedups'][i] < results['speedups'][i-1]:
                f.write(f"⚠ CONTEXT SWITCHING DEGRADATION DETECTED:\n")
                f.write(f"  Starts at: {results['thread_counts'][i]} threads\n")
                f.write(f"  Previous: {results['speedups'][i-1]:.4f}x ({results['thread_counts'][i-1]} threads)\n")
                f.write(f"  Current: {results['speedups'][i]:.4f}x\n")
                f.write(f"  Loss: {results['speedups'][i-1] - results['speedups'][i]:.4f}x\n\n")
                f.write("  EXPLANATION:\n")
                f.write("    Context switching overhead occurs when too many threads compete\n")
                f.write("    for CPU resources. The OS spends more time switching between\n")
                f.write("    threads than actually processing, causing performance to degrade.\n\n")
                break
        
        f.write("="*80 + "\n")
    
    print(f"✓ Saved: {filename}")

def main():
    """Main execution"""
    thread_counts = [2, 4, 8, 16, 24, 32]
    n_runs = 3
    
    images = [
        ('../images/lenna.png', 'Lenna'),
        ('../images/glass_ball.jpg', 'Glass_Ball'),
        ('../images/banana.jpg', 'Banana'),
    ]
    
    print("="*80)
    print("LAPLACIAN FILTER: MULTI-THREAD SCALABILITY TEST")
    print("Context Switching Impact Demonstration")
    print("="*80)
    print(f"Thread counts: {thread_counts}")
    print(f"Runs per config: {n_runs}")
    print(f"System cores: {cpu_count()}")
    print("="*80)
    
    for img_path, img_name in images:
        if not os.path.exists(img_path):
            print(f"\n⚠ Skipping {img_name}: File not found")
            continue
        
        print(f"\n{'='*80}")
        print(f"TESTING: {img_name}")
        print(f"{'='*80}")
        
        results, image_np = test_thread_scalability(img_path, thread_counts, n_runs)
        create_visualization(results, img_name, image_np)
        generate_report(results, img_name, img_path)
        
        print(f"\n{'='*80}")
        print(f"SUMMARY: {img_name}")
        print(f"{'='*80}")
        opt_idx = np.argmax(results['speedups'])
        print(f"✓ Optimal: {results['thread_counts'][opt_idx]} threads")
        print(f"✓ Speedup: {results['speedups'][opt_idx]:.2f}x")
        print(f"✓ Efficiency: {results['efficiencies'][opt_idx]:.1f}%")
        
        # Check degradation
        for i in range(1, len(results['speedups'])):
            if results['speedups'][i] < results['speedups'][i-1]:
                print(f"\n⚠ Degradation at {results['thread_counts'][i]} threads")
                print(f"  Loss: {results['speedups'][i-1] - results['speedups'][i]:.2f}x")
                break
        
        print(f"{'='*80}")
    
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE!")
    print("Check 'scalability_results/' for visualizations and reports")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
