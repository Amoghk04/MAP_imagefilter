#!/usr/bin/env python3
"""
Enhanced Comparison: Serial vs Multiple Thread Counts (2, 4, 8, 16, 24, 32)
Demonstrates context switching impact across all configurations
"""

import numpy as np
import time
import os
from matplotlib import pyplot as plt
from PIL import Image
from serial_laplacian import serial_laplacian_filter
from multiprocessing import Pool, cpu_count

# Reuse functions from multithread test
def laplacian_naive(image, diagonal=False, mode="reflect"):
    """Naive loop-based Laplacian"""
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
    return laplacian_naive(image_chunk, diagonal=False, mode="reflect")

def normalize_laplacian(laplacian_image, percentiles=(1.0, 99.0), gamma=0.8):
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
    h, w = image_np.shape
    grid_rows = max(1, int(np.sqrt(n_threads)))
    grid_cols = max(1, n_threads // grid_rows)
    
    chunks, cores, trims = split_image_grid_with_overlap(
        image_np, (grid_rows, grid_cols), overlap=1
    )
    
    if n_threads == 1 or len(chunks) == 1:
        laplacian_chunks = [apply_laplacian_chunk(chunks[0])]
    else:
        with Pool(processes=n_threads) as pool:
            laplacian_chunks = pool.map(apply_laplacian_chunk, chunks)
    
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

def comprehensive_comparison(image_path, image_name, thread_counts, n_runs=3):
    """
    Compare serial with all thread configurations
    """
    print(f"\n{'='*80}")
    print(f"TESTING: {image_name}")
    print(f"{'='*80}")
    print(f"Path: {image_path}")
    
    # Load image
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    h, w = image_np.shape
    
    print(f"Size: {w}x{h} = {w*h:,} pixels")
    print(f"Configurations: Serial + {thread_counts}")
    print(f"Runs per config: {n_runs}\n")
    
    results = {
        'configs': ['Serial'] + [f'{t} threads' for t in thread_counts],
        'thread_counts': [0] + thread_counts,  # 0 = serial
        'mean_times': [],
        'std_times': [],
        'speedups': [],
        'efficiencies': []
    }
    
    # Test Serial
    print("Testing Serial...")
    times = []
    for run in range(n_runs):
        start = time.time()
        _, _, _ = serial_laplacian_filter(image_path)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"  Run {run+1}: {elapsed:.4f}s")
    
    serial_mean = np.mean(times)
    serial_std = np.std(times)
    results['mean_times'].append(serial_mean)
    results['std_times'].append(serial_std)
    results['speedups'].append(1.0)  # Baseline
    results['efficiencies'].append(100.0)
    print(f"  Mean: {serial_mean:.4f}s ± {serial_std:.4f}s\n")
    
    # Test each thread count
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
        speedup = serial_mean / mean_t
        efficiency = (speedup / n_threads) * 100
        
        results['mean_times'].append(mean_t)
        results['std_times'].append(std_t)
        results['speedups'].append(speedup)
        results['efficiencies'].append(efficiency)
        
        print(f"  Mean: {mean_t:.4f}s ± {std_t:.4f}s")
        print(f"  Speedup vs Serial: {speedup:.2f}x\n")
    
    return results, image_np

def create_enhanced_visualization(all_results, image_names):
    """Create comprehensive comparison visualization"""
    output_dir = "comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    n_images = len(all_results)
    fig = plt.figure(figsize=(26, 18))
    
    # Extract thread counts (same for all images)
    thread_counts = all_results[0]['thread_counts'][1:]  # Exclude serial (0)
    configs = all_results[0]['configs']
    
    # === PLOT 1: Processing Time Comparison ===
    ax1 = plt.subplot(3, 4, 1)
    x_pos = np.arange(len(configs))
    width = 0.8 / n_images
    
    for idx, (results, name) in enumerate(zip(all_results, image_names)):
        offset = (idx - n_images/2) * width + width/2
        ax1.bar(x_pos + offset, results['mean_times'], width,
               label=name, alpha=0.8)
    
    ax1.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('Processing Time: Serial vs All Thread Counts', 
                  fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(configs, rotation=45, ha='right', fontsize=9)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # === PLOT 2: Speedup vs Serial ===
    ax2 = plt.subplot(3, 4, 2)
    for results, name in zip(all_results, image_names):
        ax2.plot(configs, results['speedups'], marker='o', markersize=10,
                linewidth=2.5, label=name)
    
    ax2.axhline(1, color='black', linestyle='--', linewidth=2, alpha=0.5)
    ax2.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Speedup vs Serial', fontsize=12, fontweight='bold')
    ax2.set_title('Speedup Analysis\n(Context Switching Visible)', 
                  fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(configs)))
    ax2.set_xticklabels(configs, rotation=45, ha='right', fontsize=9)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # === PLOT 3: Efficiency ===
    ax3 = plt.subplot(3, 4, 3)
    for results, name in zip(all_results, image_names):
        # Skip serial (100%)
        thread_configs = configs[1:]
        effs = results['efficiencies'][1:]
        ax3.plot(thread_configs, effs, marker='s', markersize=10,
                linewidth=2.5, label=name)
    
    ax3.axhline(50, color='orange', linestyle=':', linewidth=2, alpha=0.5)
    ax3.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Efficiency (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Parallel Efficiency\n(Lower = Context Switching)', 
                  fontsize=14, fontweight='bold')
    ax3.set_xticks(range(len(thread_configs)))
    ax3.set_xticklabels(thread_configs, rotation=45, ha='right', fontsize=9)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # === PLOT 4: Context Switching Impact ===
    ax4 = plt.subplot(3, 4, 4)
    for results, name in zip(all_results, image_names):
        speedups = results['speedups'][1:]  # Exclude serial
        
        # Find degradation
        degradation_idx = None
        for i in range(1, len(speedups)):
            if speedups[i] < speedups[i-1]:
                degradation_idx = i
                break
        
        if degradation_idx:
            optimal_speedup = speedups[degradation_idx-1]
            losses = [(optimal_speedup - s) for s in speedups[degradation_idx:]]
            degrad_threads = thread_counts[degradation_idx:]
            
            ax4.plot(degrad_threads, losses, marker='o', markersize=10,
                    linewidth=2.5, label=f'{name} (loss from optimal)')
    
    ax4.set_xlabel('Thread Count', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Speedup Loss', fontsize=12, fontweight='bold')
    ax4.set_title('Context Switching Overhead\n(Performance Degradation)', 
                  fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # === PLOT 5-7: Per-image detailed breakdown ===
    for img_idx, (results, name) in enumerate(zip(all_results, image_names)):
        ax = plt.subplot(3, 4, 5 + img_idx)
        
        # Bar chart with error bars
        x_pos = np.arange(len(configs))
        bars = ax.bar(x_pos, results['mean_times'], 
                     yerr=results['std_times'],
                     capsize=5, alpha=0.7, 
                     color=['steelblue'] + ['coral']*(len(configs)-1))
        
        # Mark optimal
        optimal_idx = np.argmax(results['speedups'])
        bars[optimal_idx].set_color('green')
        bars[optimal_idx].set_alpha(0.9)
        
        # Mark degradation zone
        speedups = results['speedups'][1:]
        for i in range(1, len(speedups)):
            if speedups[i] < speedups[i-1]:
                for j in range(i+1, len(configs)):
                    bars[j].set_color('red')
                    bars[j].set_alpha(0.6)
                break
        
        ax.set_xlabel('Configuration', fontsize=11)
        ax.set_ylabel('Time (s)', fontsize=11)
        ax.set_title(f'{name}\nBest: {configs[optimal_idx]} ({results["speedups"][optimal_idx]:.2f}x)',
                    fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
    
    # === PLOT 8: Summary Table ===
    ax8 = plt.subplot(3, 4, 8)
    ax8.axis('off')
    
    summary = "═══ COMPREHENSIVE SUMMARY ═══\n\n"
    summary += f"CPU Cores: {cpu_count()}\n"
    summary += f"Configurations Tested: {len(configs)}\n\n"
    
    for results, name in zip(all_results, image_names):
        optimal_idx = np.argmax(results['speedups'])
        optimal_config = configs[optimal_idx]
        optimal_speedup = results['speedups'][optimal_idx]
        
        # Find degradation
        speedups = results['speedups'][1:]
        degrad_at = "None"
        for i in range(1, len(speedups)):
            if speedups[i] < speedups[i-1]:
                degrad_at = configs[i+1]
                break
        
        summary += f"{name}:\n"
        summary += f"  Serial: {results['mean_times'][0]:.4f}s\n"
        summary += f"  Best: {optimal_config}\n"
        summary += f"  Speedup: {optimal_speedup:.2f}x\n"
        summary += f"  Degradation: {degrad_at}\n\n"
    
    ax8.text(0.1, 0.5, summary, fontsize=10, family='monospace',
            verticalalignment='center',
            bbox={'boxstyle': 'round', 'facecolor': 'lightyellow', 'alpha': 0.8})
    
    # === PLOTS 9-12: Speedup curves with annotations ===
    for img_idx in range(min(4, n_images)):
        ax = plt.subplot(3, 4, 9 + img_idx)
        
        if img_idx < len(all_results):
            results = all_results[img_idx]
            name = image_names[img_idx]
            
            # Plot speedup
            ax.plot(range(len(configs)), results['speedups'], 
                   marker='o', markersize=12, linewidth=3, color='coral')
            
            # Ideal line
            ideal = [1] + [t/thread_counts[0] for t in thread_counts]
            ax.plot(range(len(configs)), ideal, linestyle='--', 
                   linewidth=2, color='gray', alpha=0.5, label='Ideal')
            
            # Mark optimal
            optimal_idx = np.argmax(results['speedups'])
            ax.scatter([optimal_idx], [results['speedups'][optimal_idx]],
                      s=300, color='green', zorder=5, marker='*',
                      label='Optimal')
            
            # Mark degradation
            speedups = results['speedups'][1:]
            for i in range(1, len(speedups)):
                if speedups[i] < speedups[i-1]:
                    ax.axvline(i+1, color='red', linestyle='--', linewidth=2,
                              label='Degradation')
                    ax.axvspan(i+1, len(configs)-1, alpha=0.15, color='red')
                    break
            
            ax.set_xlabel('Configuration', fontsize=11)
            ax.set_ylabel('Speedup', fontsize=11)
            ax.set_title(f'{name} Speedup Curve', fontsize=12, fontweight='bold')
            ax.set_xticks(range(len(configs)))
            ax.set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('Laplacian Filter: Serial vs Multi-Thread Comparison\n'
                 'Comprehensive Analysis with Context Switching Impact',
                 fontsize=20, fontweight='bold')
    plt.tight_layout()
    
    filename = f'{output_dir}/serial_vs_multithread_comprehensive.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {filename}")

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
    print("COMPREHENSIVE COMPARISON: SERIAL vs ALL THREAD COUNTS")
    print("Context Switching Impact Demonstration")
    print("="*80)
    print(f"Configurations: Serial + {thread_counts}")
    print(f"System cores: {cpu_count()}")
    print(f"Runs per config: {n_runs}")
    print("="*80)
    
    all_results = []
    image_names = []
    
    for img_path, img_name in images:
        if not os.path.exists(img_path):
            print(f"\n⚠ Skipping {img_name}: Not found")
            continue
        
        results, image_np = comprehensive_comparison(
            img_path, img_name, thread_counts, n_runs
        )
        
        all_results.append(results)
        image_names.append(img_name)
        
        print(f"\n{'='*80}")
        print(f"SUMMARY: {img_name}")
        print(f"{'='*80}")
        print(f"Serial: {results['mean_times'][0]:.4f}s")
        
        # Find best parallel
        best_idx = np.argmax(results['speedups'][1:]) + 1
        print(f"Best: {results['configs'][best_idx]} - {results['mean_times'][best_idx]:.4f}s")
        print(f"Speedup: {results['speedups'][best_idx]:.2f}x")
        
        # Check degradation
        speedups = results['speedups'][1:]
        for i in range(1, len(speedups)):
            if speedups[i] < speedups[i-1]:
                print(f"\n⚠ Context switching at {results['configs'][i+1]}")
                print(f"  Loss: {speedups[i-1] - speedups[i]:.2f}x")
                break
        
        print(f"{'='*80}")
    
    if all_results:
        create_enhanced_visualization(all_results, image_names)
    
    print(f"\n{'='*80}")
    print("COMPARISON COMPLETE!")
    print("Check 'comparison_results/' for visualizations")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
