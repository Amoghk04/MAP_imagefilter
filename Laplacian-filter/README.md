# Laplacian Filter - Serial vs Parallel Implementation

This directory contains implementations of the Laplacian edge detection filter in both serial and parallel modes, along with comprehensive comparison and scalability analysis tools.

## Overview

The Laplacian filter is a second-order derivative operator that detects edges in images by identifying areas of rapid intensity change. This implementation uses scipy's `laplace` function and demonstrates the performance benefits of parallel processing.

## Files

### Core Implementations

1. **serial_laplacian.py** - Serial (single-threaded) implementation
   - Processes images sequentially
   - Simple and straightforward approach
   - Baseline for performance comparison

2. **parallel_laplacian.py** - Parallel (multi-threaded) implementation
   - Uses multiprocessing to divide work across CPU cores
   - Grid-based image splitting for optimal parallelization
   - Automatically adapts to available CPU cores

3. **comparison.py** - Comprehensive comparison tool
   - Runs both serial and parallel implementations
   - Generates detailed performance metrics
   - Creates visual comparisons and analysis plots
   - Outputs performance reports

4. **scalability_test.py** - Scalability analysis tool
   - Tests performance across multiple images
   - Runs multiple iterations for statistical accuracy
   - Analyzes speedup and efficiency metrics
   - Generates scalability reports

## Usage

### Prerequisites

Install required packages:
```bash
pip install -r ../requirements.txt
```

Required packages:
- numpy
- scipy
- Pillow (PIL)
- matplotlib
- multiprocessing (built-in)

### Running Individual Implementations

**Serial Implementation:**
```bash
cd Laplacian-filter
python serial_laplacian.py
```

**Parallel Implementation:**
```bash
python parallel_laplacian.py
```

### Running Comparisons

**Comprehensive Comparison:**
```bash
python comparison.py
```

This will:
- Process all available test images with both serial and parallel methods
- Generate detailed comparison visualizations
- Create performance reports showing speedup and efficiency
- Output visual results showing edge detection quality

**Scalability Test:**
```bash
python scalability_test.py
```

This will:
- Run multiple iterations for statistical accuracy
- Test scalability across different image sizes
- Analyze throughput and efficiency
- Generate comprehensive scalability reports

## Output Directories

The scripts create the following directories with results:

- **serial_results/** - Serial implementation outputs
  - Original and filtered images
  - Individual result comparisons
  - Performance analysis plots

- **parallel_results/** - Parallel implementation outputs
  - Original and filtered images
  - Individual result comparisons
  - Performance analysis plots

- **comparison_results/** - Comparison outputs
  - Comprehensive comparison visualizations
  - Detailed per-image analysis
  - Performance reports (TXT format)
  - Side-by-side comparisons

- **scalability_results/** - Scalability test outputs
  - Scalability analysis plots
  - Detailed performance reports
  - Statistical analysis

## Understanding the Results

### Key Metrics

1. **Processing Time**: Time taken to apply the filter
2. **Speedup**: Ratio of serial time to parallel time (higher is better)
3. **Efficiency**: Speedup divided by number of CPU cores (as percentage)
4. **Throughput**: Megapixels processed per second
5. **Accuracy**: Pixel difference between serial and parallel results

### Expected Performance

- **Speedup > 1.0x**: Parallel is faster than serial
- **Efficiency > 50%**: Good utilization of CPU cores
- **Pixel Difference ≈ 0**: Both methods produce identical results

The Laplacian filter typically shows good parallelization benefits for:
- Larger images (> 500x500 pixels)
- Systems with 4+ CPU cores
- Multiple image processing tasks

### Visual Outputs

The comparison tools generate several types of visualizations:

1. **Processing Time Comparisons**: Bar charts showing serial vs parallel times
2. **Speedup Analysis**: Shows how much faster parallel processing is
3. **Efficiency Charts**: Shows CPU core utilization
4. **Edge Detection Results**: Side-by-side visual comparisons
5. **Difference Maps**: Heat maps showing pixel differences
6. **Scalability Plots**: Performance across different image sizes

## Algorithm Details

### Laplacian Filter

The Laplacian operator is defined as:
```
∇²f = ∂²f/∂x² + ∂²f/∂y²
```

It highlights regions of rapid intensity change (edges) by computing the sum of second derivatives.

### Parallel Strategy

The parallel implementation uses a grid-based approach:
1. Divide image into rectangular chunks
2. Process each chunk independently on separate CPU cores
3. Reassemble chunks into final result

Grid size is automatically optimized based on:
- Number of available CPU cores
- Image dimensions
- Image size (total pixels)

## Test Images

The scripts use images from the `../images/` directory:
- **lenna.png**: Standard test image (512x512)
- **glass_ball.jpg**: Alternative test image

Add your own test images to the images directory to test with different sizes and content.

## Performance Tips

1. **For Best Parallel Performance:**
   - Use larger images (> 1 megapixel)
   - Ensure multiple CPU cores are available
   - Close other CPU-intensive applications

2. **For Debugging:**
   - Start with single image tests
   - Check output directories for visual results
   - Review performance reports for metrics

3. **For Benchmarking:**
   - Run scalability_test.py for statistical accuracy
   - Use multiple iterations to account for system variance
   - Test with various image sizes

## Example Output

After running `comparison.py`, you'll see console output like:

```
=== Comprehensive Laplacian Filter Comparison ===
Testing 2 images
CPU cores available: 8

============================================================
Testing: Lenna
Path: ../images/lenna.png
Size: 512x512 = 262,144 pixels

--- Serial Implementation ---
Serial time: 0.0234 seconds

--- Parallel Implementation ---
Parallel time: 0.0156 seconds

--- Performance Metrics ---
Speedup: 1.50x
Efficiency: 18.75%
Max pixel difference: 0.0000
Mean pixel difference: 0.0000
```

## Technical Notes

- Both implementations produce identical results (verified by pixel-perfect comparison)
- The parallel implementation includes minimal overhead from process creation
- Optimal performance depends on image size relative to CPU core count
- Very small images may show better performance with serial processing due to parallelization overhead

## License

This implementation is part of the MAP (Multicore Architecture and Programming) course project.

## Author

Created for demonstrating parallel processing concepts in image filtering applications.
