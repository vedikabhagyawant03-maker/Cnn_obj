"""
PYNQ CNN Accelerator Driver
Project: CNN Accelerator for PYNQ Z2
Description: Python driver class for controlling the CNN accelerator overlay
             on PYNQ Z2. Handles DMA transfers, register configuration,
             layer-by-layer execution, and performance measurement.
"""

import os
import json
import time
import struct
import numpy as np

# Try importing PYNQ libraries (only available on the board)
try:
    from pynq import Overlay, allocate, MMIO
    HAS_PYNQ = True
except ImportError:
    HAS_PYNQ = False
    print("INFO: PYNQ library not found. Running in simulation mode.")


# =============================================================================
# Register Map (must match cnn_accel_top.v)
# =============================================================================
REG_CTRL       = 0x00  # bit[0]=start, bit[1]=load_weights_mode
REG_STATUS     = 0x04  # bit[0]=idle, bit[1]=done
REG_IMG_W      = 0x08  # Input width
REG_IMG_H      = 0x0C  # Input height
REG_IN_CH      = 0x10  # Input channels
REG_OUT_CH     = 0x14  # Output channels
REG_STRIDE     = 0x18  # Convolution stride
REG_POOL_EN    = 0x1C  # Enable pooling
REG_ACT_MODE   = 0x20  # Activation mode
REG_SHIFT      = 0x24  # Requantization shift
REG_NUM_PIXELS = 0x28  # Total input pixels

# DMA Register Map (AXI DMA)
DMA_MM2S_CTRL    = 0x00
DMA_MM2S_STATUS  = 0x04
DMA_MM2S_ADDR    = 0x18
DMA_MM2S_LEN     = 0x28
DMA_S2MM_CTRL    = 0x30
DMA_S2MM_STATUS  = 0x34
DMA_S2MM_ADDR    = 0x48
DMA_S2MM_LEN     = 0x58


class CNNAccelerator:
    """
    Driver for the CNN accelerator FPGA overlay on PYNQ Z2.
    
    Usage:
        accel = CNNAccelerator("cnn_accel.bit")
        accel.load_model("weights/layer_config.json")
        result = accel.run_inference(image)
    """
    
    def __init__(self, bitstream_path=None, simulation=False):
        """
        Initialize the CNN accelerator.
        
        Args:
            bitstream_path: Path to .bit file (must have matching .hwh)
            simulation: If True, run in simulation mode without hardware
        """
        self.simulation = simulation or not HAS_PYNQ
        self.layer_configs = []
        self.layer_weights = {}
        self.performance_log = []
        
        if not self.simulation and bitstream_path:
            print(f"Loading overlay: {bitstream_path}")
            self.overlay = Overlay(bitstream_path)
            
            # Get references to IP blocks
            self.dma = self.overlay.axi_dma_0
            self.accel_mmio = MMIO(self.overlay.ip_dict['cnn_accel_0']['phys_addr'],
                                    self.overlay.ip_dict['cnn_accel_0']['addr_range'])
            
            print("Overlay loaded successfully.")
            print(f"IP blocks: {list(self.overlay.ip_dict.keys())}")
            
            # Check accelerator is idle
            status = self.read_reg(REG_STATUS)
            print(f"Accelerator status: 0x{status:08X} ({'idle' if status & 1 else 'busy'})")
        else:
            print("Running in SIMULATION mode (no FPGA hardware)")
            self.overlay = None
            self.dma = None
            self.accel_mmio = None
    
    def read_reg(self, offset):
        """Read a control register."""
        if self.simulation:
            return 0x1  # Simulate idle status
        return self.accel_mmio.read(offset)
    
    def write_reg(self, offset, value):
        """Write a control register."""
        if self.simulation:
            return
        self.accel_mmio.write(offset, value)
    
    def wait_for_idle(self, timeout_ms=5000):
        """Wait for accelerator to become idle."""
        if self.simulation:
            return True
        
        start = time.perf_counter()
        while True:
            status = self.read_reg(REG_STATUS)
            if status & 0x1:  # idle bit
                return True
            if (time.perf_counter() - start) * 1000 > timeout_ms:
                print(f"ERROR: Timeout waiting for idle (status=0x{status:08X})")
                return False
            time.sleep(0.001)
    
    def wait_for_done(self, timeout_ms=10000):
        """Wait for accelerator to signal done."""
        if self.simulation:
            time.sleep(0.001)  # Simulate some latency
            return True
        
        start = time.perf_counter()
        while True:
            status = self.read_reg(REG_STATUS)
            if status & 0x2:  # done bit
                return True
            if (time.perf_counter() - start) * 1000 > timeout_ms:
                print(f"ERROR: Timeout waiting for done (status=0x{status:08X})")
                return False
            time.sleep(0.0001)
    
    def load_model(self, config_path):
        """
        Load model configuration and weights from disk.
        
        Args:
            config_path: Path to layer_config.json
        """
        weights_dir = os.path.dirname(config_path)
        
        with open(config_path, 'r') as f:
            model_config = json.load(f)
        
        self.layer_configs = model_config["layers"]
        self.model_info = {
            "model": model_config.get("model", "unknown"),
            "input_size": model_config.get("input_size", 416),
            "num_classes": model_config.get("num_classes", 20),
            "anchors": model_config.get("anchors", []),
        }
        
        print(f"Model: {self.model_info['model']}")
        print(f"Input: {self.model_info['input_size']}x{self.model_info['input_size']}")
        print(f"Classes: {self.model_info['num_classes']}")
        print(f"Layers: {len(self.layer_configs)}")
        
        # Load weights into memory
        for cfg in self.layer_configs:
            layer_id = cfg["layer_id"]
            w_path = os.path.join(weights_dir, cfg["weight_file"])
            b_path = os.path.join(weights_dir, cfg["bias_file"])
            
            if os.path.exists(w_path) and os.path.exists(b_path):
                weights = np.fromfile(w_path, dtype=np.int8)
                bias = np.fromfile(b_path, dtype=np.int32)
                self.layer_weights[layer_id] = {
                    "weights": weights,
                    "bias": bias,
                }
            else:
                print(f"WARNING: Missing weight files for layer {layer_id}")
        
        print(f"Loaded weights for {len(self.layer_weights)} layers.")
    
    def configure_layer(self, layer_cfg):
        """Write layer parameters to AXI-Lite registers."""
        self.write_reg(REG_IMG_W,      layer_cfg.get("img_w", 416))
        self.write_reg(REG_IMG_H,      layer_cfg.get("img_h", 416))
        self.write_reg(REG_IN_CH,      layer_cfg.get("in_channels", 3))
        self.write_reg(REG_OUT_CH,     layer_cfg.get("out_channels", 16))
        self.write_reg(REG_STRIDE,     layer_cfg.get("stride", 1))
        self.write_reg(REG_POOL_EN,    1 if layer_cfg.get("pool", False) else 0)
        
        act_map = {"linear": 0, "relu": 1, "leaky": 2}
        self.write_reg(REG_ACT_MODE, act_map.get(layer_cfg.get("activation", "relu"), 1))
        
        shift = layer_cfg.get("shift", 8)
        self.write_reg(REG_SHIFT, shift)
        
        num_pixels = layer_cfg.get("img_w", 416) * layer_cfg.get("img_h", 416)
        self.write_reg(REG_NUM_PIXELS, num_pixels)
    
    def load_weights_to_fpga(self, layer_id):
        """Transfer weights for a layer to the FPGA via DMA."""
        if layer_id not in self.layer_weights:
            print(f"WARNING: No weights for layer {layer_id}")
            return
        
        weights = self.layer_weights[layer_id]["weights"]
        
        if self.simulation:
            return
        
        # Allocate DMA buffer
        weight_buf = allocate(shape=(len(weights),), dtype=np.int8)
        weight_buf[:] = weights
        
        # Set accelerator to weight-loading mode
        self.write_reg(REG_CTRL, 0x3)  # start=1, load_weights=1
        
        # DMA transfer: weights -> FPGA
        self.dma.sendchannel.transfer(weight_buf)
        self.dma.sendchannel.wait()
        
        # Wait for weight loading to complete
        self.wait_for_done()
        
        # Clear control register
        self.write_reg(REG_CTRL, 0x0)
        
        weight_buf.freebuffer()
    
    def run_layer(self, layer_id, input_data):
        """
        Execute a single CNN layer on the FPGA.
        
        Args:
            layer_id: Layer index
            input_data: Input feature map as numpy array (INT8)
        
        Returns:
            output_data: Output feature map (INT8)
        """
        cfg = self.layer_configs[layer_id]
        
        # Calculate output dimensions
        in_h = cfg.get("img_h", input_data.shape[0] if input_data.ndim >= 2 else 416)
        in_w = cfg.get("img_w", input_data.shape[1] if input_data.ndim >= 2 else 416)
        k = cfg["kernel_size"]
        stride = cfg.get("stride", 1)
        
        out_h = (in_h - k + 2 * (k // 2)) // stride + 1  # with same padding
        out_w = (in_w - k + 2 * (k // 2)) // stride + 1
        
        if cfg.get("pool", False):
            out_h //= 2
            out_w //= 2
        
        out_ch = cfg["out_channels"]
        output_size = out_ch * out_h * out_w
        
        if self.simulation:
            # Simulate: just return random output with correct shape
            time.sleep(0.001)
            return np.random.randint(-128, 127, output_size, dtype=np.int8)
        
        # Allocate DMA buffers
        input_buf = allocate(shape=(len(input_data),), dtype=np.int8)
        output_buf = allocate(shape=(output_size,), dtype=np.int8)
        
        input_buf[:] = input_data.flatten()
        
        # Load weights for this layer
        self.load_weights_to_fpga(layer_id)
        
        # Configure layer parameters  
        layer_cfg_hw = {
            "img_w": in_w,
            "img_h": in_h,
            "in_channels": cfg["in_channels"],
            "out_channels": out_ch,
            "stride": stride,
            "pool": cfg.get("pool", False),
            "activation": cfg.get("activation", "relu"),
            "shift": cfg.get("shift", 8),
        }
        self.configure_layer(layer_cfg_hw)
        
        # Start processing
        self.write_reg(REG_CTRL, 0x1)  # start=1, load_weights=0
        
        # DMA transfer: input -> FPGA and FPGA -> output (concurrently)
        self.dma.sendchannel.transfer(input_buf)
        self.dma.recvchannel.transfer(output_buf)
        
        # Wait for completion
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()
        self.wait_for_done()
        
        # Clear control
        self.write_reg(REG_CTRL, 0x0)
        
        # Copy output
        result = np.array(output_buf, dtype=np.int8)
        
        input_buf.freebuffer()
        output_buf.freebuffer()
        
        return result
    
    def run_inference(self, image_int8):
        """
        Run full model inference (all layers sequentially).
        
        Args:
            image_int8: Preprocessed input image as INT8 numpy array
                       Shape: (C, H, W) or (H, W, C)
        
        Returns:
            output: Raw model output tensor
            total_time_ms: Total inference time in milliseconds
        """
        x = image_int8.flatten().astype(np.int8)
        layer_times = []
        
        t_total_start = time.perf_counter()
        
        for i, cfg in enumerate(self.layer_configs):
            t_start = time.perf_counter()
            
            x = self.run_layer(i, x)
            
            t_end = time.perf_counter()
            layer_time = (t_end - t_start) * 1000
            layer_times.append(layer_time)
        
        total_time = (time.perf_counter() - t_total_start) * 1000
        
        self.performance_log.append({
            "total_ms": total_time,
            "layer_times_ms": layer_times,
        })
        
        return x, total_time
    
    def benchmark(self, num_iterations=50):
        """
        Run performance benchmark.
        
        Returns:
            results: Dictionary with performance metrics
        """
        input_size = self.model_info.get("input_size", 416)
        test_input = np.random.randint(-128, 127, (3, input_size, input_size), dtype=np.int8)
        
        print(f"\n{'='*60}")
        print(f"  FPGA Accelerator Benchmark ({num_iterations} iterations)")
        print(f"{'='*60}")
        
        times = []
        for i in range(num_iterations):
            _, t = self.run_inference(test_input)
            times.append(t)
            if (i + 1) % 10 == 0:
                print(f"  Iteration {i+1}/{num_iterations}: {t:.2f} ms")
        
        avg_time = np.mean(times)
        fps = 1000.0 / avg_time
        
        results = {
            "platform": "FPGA (PYNQ Z2)" if not self.simulation else "Simulation",
            "avg_latency_ms": float(avg_time),
            "min_latency_ms": float(np.min(times)),
            "max_latency_ms": float(np.max(times)),
            "fps": float(fps),
            "iterations": num_iterations,
        }
        
        print(f"\n  Average latency: {avg_time:.2f} ms")
        print(f"  FPS: {fps:.1f}")
        print(f"{'='*60}")
        
        return results
    
    def compare_with_cpu(self, cpu_results_path):
        """Compare FPGA performance against CPU baseline."""
        if not os.path.exists(cpu_results_path):
            print(f"CPU baseline results not found: {cpu_results_path}")
            return
        
        with open(cpu_results_path, 'r') as f:
            cpu_results = json.load(f)
        
        fpga_results = self.benchmark(num_iterations=20)
        
        speedup = cpu_results["avg_latency_ms"] / fpga_results["avg_latency_ms"]
        
        print(f"\n{'='*60}")
        print(f"  PERFORMANCE COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Metric':<25s} {'CPU':>12s} {'FPGA':>12s} {'Speedup':>10s}")
        print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10}")
        print(f"  {'Avg Latency (ms)':<25s} {cpu_results['avg_latency_ms']:>12.1f} "
              f"{fpga_results['avg_latency_ms']:>12.1f} {speedup:>9.1f}x")
        print(f"  {'FPS':<25s} {cpu_results['fps']:>12.2f} "
              f"{fpga_results['fps']:>12.2f} {speedup:>9.1f}x")
        print(f"{'='*60}")
        
        return {"cpu": cpu_results, "fpga": fpga_results, "speedup": speedup}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PYNQ CNN Accelerator Driver")
    parser.add_argument("--bitstream", type=str, default=None, help="Path to .bit file")
    parser.add_argument("--model", type=str, default=os.path.join(os.path.dirname(__file__), "..", "..", "model", "weights", "layer_config.json"))
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--simulate", action="store_true", help="Run in simulation mode")
    
    args = parser.parse_args()
    
    accel = CNNAccelerator(
        bitstream_path=args.bitstream,
        simulation=args.simulate or args.bitstream is None
    )
    
    accel.load_model(args.model)
    
    if args.benchmark:
        accel.benchmark()
