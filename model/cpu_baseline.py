"""
CPU Baseline Inference
Project: CNN Accelerator for PYNQ Z2
Description: Pure CPU (NumPy) inference of quantized Tiny-YOLO v2 
             for performance comparison against FPGA accelerator.
"""

import os
import json
import time
import numpy as np


class CPUInference:
    """INT8 quantized CNN inference on CPU using NumPy."""
    
    def __init__(self, weights_dir="weights"):
        self.weights_dir = weights_dir
        self.layers = []
        self.load_config()
    
    def load_config(self):
        """Load model configuration and weights."""
        config_path = os.path.join(self.weights_dir, "layer_config.json")
        
        if not os.path.exists(config_path):
            print(f"WARNING: {config_path} not found. Run quantize_model.py first.")
            return
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        print(f"Loading model: {self.config['model']}")
        print(f"Input size: {self.config['input_size']}x{self.config['input_size']}")
        print(f"Number of layers: {self.config['num_layers']}")
        
        # Load weights for each layer
        for layer_cfg in self.config["layers"]:
            w_path = os.path.join(self.weights_dir, layer_cfg["weight_file"])
            b_path = os.path.join(self.weights_dir, layer_cfg["bias_file"])
            
            if os.path.exists(w_path) and os.path.exists(b_path):
                weights = np.fromfile(w_path, dtype=np.int8)
                out_ch = layer_cfg["out_channels"]
                in_ch = layer_cfg["in_channels"]
                k = layer_cfg["kernel_size"]
                weights = weights.reshape(out_ch, in_ch, k, k)
                
                bias = np.fromfile(b_path, dtype=np.int32)
                
                self.layers.append({
                    "config": layer_cfg,
                    "weights": weights,
                    "bias": bias,
                })
                print(f"  Loaded layer {layer_cfg['layer_id']}: {layer_cfg['name']} "
                      f"({in_ch}x{k}x{k} -> {out_ch})")
            else:
                print(f"  WARNING: Weight files missing for layer {layer_cfg['layer_id']}")
    
    def conv2d_int8(self, input_data, weights, bias, stride=1, padding=1):
        """
        INT8 2D convolution using NumPy (no GPU).
        Simulates what the FPGA hardware does.
        """
        N, C_in, H, W = input_data.shape
        C_out, C_in_w, K, K2 = weights.shape
        assert C_in == C_in_w and K == K2
        
        # Apply padding
        if padding > 0:
            input_padded = np.pad(input_data, 
                                  ((0,0), (0,0), (padding,padding), (padding,padding)),
                                  mode='constant', constant_values=0)
        else:
            input_padded = input_data
        
        H_out = (H + 2*padding - K) // stride + 1
        W_out = (W + 2*padding - K) // stride + 1
        
        output = np.zeros((N, C_out, H_out, W_out), dtype=np.int32)
        
        # Convolution (im2col style for INT8)
        for n in range(N):
            for oc in range(C_out):
                for oh in range(H_out):
                    for ow in range(W_out):
                        h_start = oh * stride
                        w_start = ow * stride
                        
                        # Extract window
                        window = input_padded[n, :, h_start:h_start+K, w_start:w_start+K]
                        
                        # MAC: INT8 * INT8 -> INT32
                        val = np.sum(window.astype(np.int32) * weights[oc].astype(np.int32))
                        output[n, oc, oh, ow] = val + bias[oc]
        
        return output
    
    def relu_int8(self, data):
        """ReLU activation on INT8 data."""
        return np.maximum(data, 0)
    
    def leaky_relu_int8(self, data, alpha_shift=3):
        """Leaky ReLU: negative values shifted right by alpha_shift bits."""
        result = data.copy()
        mask = data < 0
        result[mask] = data[mask] >> alpha_shift
        return result
    
    def maxpool2x2(self, data):
        """2x2 max pooling with stride 2."""
        N, C, H, W = data.shape
        H_out = H // 2
        W_out = W // 2
        
        output = np.zeros((N, C, H_out, W_out), dtype=data.dtype)
        for h in range(H_out):
            for w in range(W_out):
                window = data[:, :, h*2:h*2+2, w*2:w*2+2]
                output[:, :, h, w] = np.max(window, axis=(2, 3))
        
        return output
    
    def requantize(self, data, scale, bits=8):
        """Requantize INT32 accumulation result back to INT8."""
        shift = max(0, int(np.round(np.log2(1.0 / scale)))) if scale > 0 else 8
        result = data >> shift
        result = np.clip(result, -128, 127).astype(np.int8)
        return result
    
    def run_inference(self, image):
        """
        Run full model inference on a single image.
        
        Args:
            image: numpy array, shape (H, W, 3), uint8 RGB
        
        Returns:
            output: raw model output tensor
            layer_times: list of per-layer latency in ms
        """
        # Preprocess: resize to 416x416, normalize to INT8
        from software.utils.preprocess import preprocess_image
        input_data = preprocess_image(image, target_size=self.config["input_size"])
        input_data = input_data.reshape(1, 3, self.config["input_size"], self.config["input_size"])
        
        layer_times = []
        x = input_data
        
        for layer_info in self.layers:
            cfg = layer_info["config"]
            t_start = time.perf_counter()
            
            # Convolution
            stride = cfg.get("stride", 1)
            padding = cfg["kernel_size"] // 2  # Same padding
            
            output_int32 = self.conv2d_int8(
                x, layer_info["weights"], layer_info["bias"],
                stride=stride, padding=padding
            )
            
            # Requantize to INT8
            x = self.requantize(output_int32, cfg["scale"])
            
            # Activation
            if cfg["activation"] == "leaky":
                x = self.leaky_relu_int8(x)
            elif cfg["activation"] == "relu":
                x = self.relu_int8(x)
            
            # Pooling
            if cfg.get("pool", False):
                x = self.maxpool2x2(x)
            
            t_end = time.perf_counter()
            layer_time_ms = (t_end - t_start) * 1000
            layer_times.append(layer_time_ms)
            
            print(f"  Layer {cfg['layer_id']:2d} ({cfg['name']:6s}): "
                  f"output shape = {x.shape}, time = {layer_time_ms:.2f} ms")
        
        return x, layer_times
    
    def benchmark(self, num_iterations=10):
        """Run benchmark with random input images."""
        print(f"\n{'='*60}")
        print(f"  CPU Baseline Benchmark ({num_iterations} iterations)")
        print(f"{'='*60}")
        
        input_size = self.config.get("input_size", 416)
        
        # Generate random test image
        test_image = np.random.randint(0, 256, (input_size, input_size, 3), dtype=np.uint8)
        
        # Warmup
        print("\nWarmup run...")
        input_data = (test_image.astype(np.float32) / 255.0 * 254 - 127).astype(np.int8)
        input_data = input_data.transpose(2, 0, 1).reshape(1, 3, input_size, input_size)
        
        total_times = []
        layer_times_all = []
        
        for i in range(num_iterations):
            t_start = time.perf_counter()
            
            x = input_data.copy()
            layer_times = []
            
            for layer_info in self.layers:
                cfg = layer_info["config"]
                tl_start = time.perf_counter()
                
                padding = cfg["kernel_size"] // 2
                output_int32 = self.conv2d_int8(
                    x, layer_info["weights"], layer_info["bias"],
                    stride=cfg.get("stride", 1), padding=padding
                )
                x = self.requantize(output_int32, cfg["scale"])
                
                if cfg["activation"] == "leaky":
                    x = self.leaky_relu_int8(x)
                elif cfg["activation"] == "relu":
                    x = self.relu_int8(x)
                
                if cfg.get("pool", False):
                    x = self.maxpool2x2(x)
                
                layer_times.append((time.perf_counter() - tl_start) * 1000)
            
            total_time = (time.perf_counter() - t_start) * 1000
            total_times.append(total_time)
            layer_times_all.append(layer_times)
            
            print(f"  Iteration {i+1}/{num_iterations}: {total_time:.1f} ms")
        
        # Statistics
        avg_time = np.mean(total_times)
        min_time = np.min(total_times)
        max_time = np.max(total_times)
        fps = 1000.0 / avg_time
        
        avg_layer_times = np.mean(layer_times_all, axis=0)
        
        results = {
            "platform": "CPU (NumPy)",
            "model": self.config.get("model", "unknown"),
            "input_size": input_size,
            "num_iterations": num_iterations,
            "avg_latency_ms": float(avg_time),
            "min_latency_ms": float(min_time),
            "max_latency_ms": float(max_time),
            "fps": float(fps),
            "per_layer_ms": [float(t) for t in avg_layer_times],
        }
        
        print(f"\n{'='*60}")
        print(f"  RESULTS")
        print(f"{'='*60}")
        print(f"  Average latency: {avg_time:.1f} ms")
        print(f"  Min latency:     {min_time:.1f} ms")
        print(f"  Max latency:     {max_time:.1f} ms")
        print(f"  FPS:             {fps:.2f}")
        print(f"{'='*60}")
        
        # Save results
        results_path = os.path.join(self.weights_dir, "..", "cpu_baseline_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_path}")
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CPU baseline inference benchmark")
    parser.add_argument("--weights", type=str, default="d:/Cnn_obj/model/weights", help="Weights directory")
    parser.add_argument("--iterations", type=int, default=5, help="Number of benchmark iterations")
    
    args = parser.parse_args()
    
    cpu_inf = CPUInference(weights_dir=args.weights)
    
    if cpu_inf.layers:
        cpu_inf.benchmark(num_iterations=args.iterations)
    else:
        print("No model loaded. Run quantize_model.py first to generate weights.")
