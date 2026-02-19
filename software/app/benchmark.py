"""
Performance Benchmarking Script
Project: CNN Accelerator for PYNQ Z2
Description: Comprehensive benchmarking comparing CPU vs FPGA performance.
"""

import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from software.overlay.cnn_driver import CNNAccelerator


def run_benchmark(model_config, bitstream=None, iterations=50, simulate=True):
    """Run full benchmark suite."""
    
    print("=" * 70)
    print("  CNN Accelerator Performance Benchmark")
    print("  PYNQ Z2 (Zynq-7020) - ARM Bharat AI-SoC Challenge PS5")
    print("=" * 70)
    
    # Initialize accelerator
    accel = CNNAccelerator(
        bitstream_path=bitstream,
        simulation=simulate or bitstream is None
    )
    accel.load_model(model_config)
    
    input_size = accel.model_info.get("input_size", 416)
    
    # Generate test input
    test_input = np.random.randint(-128, 127, (3, input_size, input_size), dtype=np.int8)
    
    # =========================================================================
    # FPGA Benchmark
    # =========================================================================
    print(f"\n--- FPGA Inference Benchmark ({iterations} iterations) ---")
    
    fpga_times = []
    for i in range(iterations):
        t_start = time.perf_counter()
        output, _ = accel.run_inference(test_input)
        t_end = time.perf_counter()
        
        fpga_times.append((t_end - t_start) * 1000)
        
        if (i + 1) % 10 == 0:
            print(f"  Iteration {i+1}/{iterations}: {fpga_times[-1]:.2f} ms")
    
    fpga_avg = np.mean(fpga_times)
    fpga_fps = 1000.0 / fpga_avg
    
    # =========================================================================
    # CPU Baseline (if available)
    # =========================================================================
    cpu_results_path = os.path.join(os.path.dirname(model_config), "..", "cpu_baseline_results.json")
    cpu_avg = None
    cpu_fps = None
    
    if os.path.exists(cpu_results_path):
        with open(cpu_results_path, 'r') as f:
            cpu_data = json.load(f)
        cpu_avg = cpu_data.get("avg_latency_ms", None)
        cpu_fps = cpu_data.get("fps", None)
        print(f"\n  CPU baseline loaded: {cpu_avg:.1f} ms ({cpu_fps:.2f} FPS)")
    
    # =========================================================================
    # Results Summary
    # =========================================================================
    speedup = cpu_avg / fpga_avg if cpu_avg else "N/A"
    
    print(f"\n{'=' * 70}")
    print(f"  BENCHMARK RESULTS")
    print(f"{'=' * 70}")
    print(f"")
    print(f"  {'Metric':<30s} {'Value':>15s}")
    print(f"  {'-'*30} {'-'*15}")
    print(f"  {'Model':<30s} {accel.model_info.get('model', 'unknown'):>15s}")
    print(f"  {'Input Size':<30s} {f'{input_size}x{input_size}':>15s}")
    print(f"  {'Iterations':<30s} {iterations:>15d}")
    print(f"  {''}")
    print(f"  {'FPGA Avg Latency (ms)':<30s} {fpga_avg:>15.2f}")
    print(f"  {'FPGA Min Latency (ms)':<30s} {np.min(fpga_times):>15.2f}")
    print(f"  {'FPGA Max Latency (ms)':<30s} {np.max(fpga_times):>15.2f}")
    print(f"  {'FPGA FPS':<30s} {fpga_fps:>15.1f}")
    
    if cpu_avg:
        print(f"  {''}")
        print(f"  {'CPU Avg Latency (ms)':<30s} {cpu_avg:>15.1f}")
        print(f"  {'CPU FPS':<30s} {cpu_fps:>15.2f}")
        print(f"  {'Speedup (CPU/FPGA)':<30s} {f'{speedup:.1f}x':>15s}")
    
    print(f"{'=' * 70}")
    
    # Save results
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": accel.model_info.get("model", "unknown"),
        "input_size": input_size,
        "iterations": iterations,
        "platform": "FPGA (PYNQ Z2)" if not simulate else "Simulation",
        "fpga": {
            "avg_latency_ms": float(fpga_avg),
            "min_latency_ms": float(np.min(fpga_times)),
            "max_latency_ms": float(np.max(fpga_times)),
            "std_latency_ms": float(np.std(fpga_times)),
            "fps": float(fpga_fps),
        },
    }
    
    if cpu_avg:
        results["cpu"] = {
            "avg_latency_ms": float(cpu_avg),
            "fps": float(cpu_fps),
        }
        results["speedup"] = float(speedup) if isinstance(speedup, (int, float)) else None
    
    output_path = os.path.join(os.path.dirname(model_config), "..", "benchmark_results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CNN Accelerator Benchmark")
    parser.add_argument("--model", type=str, 
                       default="d:/Cnn_obj/model/weights/layer_config.json")
    parser.add_argument("--bitstream", type=str, default=None)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--simulate", action="store_true")
    
    args = parser.parse_args()
    
    run_benchmark(
        model_config=args.model,
        bitstream=args.bitstream,
        iterations=args.iterations,
        simulate=args.simulate or args.bitstream is None
    )
