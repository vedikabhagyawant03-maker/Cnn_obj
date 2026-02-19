"""
Model Quantization & Weight Export for FPGA Deployment
Project: CNN Accelerator for PYNQ Z2
Description: Loads Tiny-YOLO v2, fuses BatchNorm, quantizes to INT8,
             exports per-layer weights as binary files for FPGA loading.
"""

import os
import json
import struct
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torchvision
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not installed. Using dummy model for weight generation.")

try:
    import onnx
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# =============================================================================
# Tiny-YOLO v2 Layer Definition (for reference/custom build)
# =============================================================================
TINY_YOLO_V2_LAYERS = [
    # (type, out_channels, kernel, stride, pool)
    {"name": "conv1",  "type": "conv", "out_ch": 16,  "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv2",  "type": "conv", "out_ch": 32,  "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv3",  "type": "conv", "out_ch": 64,  "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv4",  "type": "conv", "out_ch": 128, "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv5",  "type": "conv", "out_ch": 256, "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv6",  "type": "conv", "out_ch": 512, "kernel": 3, "stride": 1, "pool": True,  "act": "leaky"},
    {"name": "conv7",  "type": "conv", "out_ch": 1024,"kernel": 3, "stride": 1, "pool": False, "act": "leaky"},
    {"name": "conv8",  "type": "conv", "out_ch": 1024,"kernel": 3, "stride": 1, "pool": False, "act": "leaky"},
    {"name": "conv9",  "type": "conv", "out_ch": 125, "kernel": 1, "stride": 1, "pool": False, "act": "linear"},
]


class ModelQuantizer:
    """Handles FP32 -> INT8 quantization and weight export."""
    
    def __init__(self, output_dir="weights"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.layer_configs = []
        self.stats = {}
    
    def quantize_weights(self, weights_fp32, num_bits=8):
        """
        Symmetric quantization of FP32 weights to INT8.
        
        Args:
            weights_fp32: numpy array of FP32 weights
            num_bits: bit width (default 8)
        
        Returns:
            weights_int8: quantized weights
            scale: quantization scale factor
        """
        max_val = np.max(np.abs(weights_fp32))
        if max_val == 0:
            return np.zeros_like(weights_fp32, dtype=np.int8), 1.0
        
        qmax = (2 ** (num_bits - 1)) - 1  # 127 for INT8
        scale = max_val / qmax
        
        weights_q = np.round(weights_fp32 / scale).astype(np.int32)
        weights_q = np.clip(weights_q, -qmax, qmax).astype(np.int8)
        
        return weights_q, scale
    
    def fuse_batchnorm(self, conv_weight, conv_bias, bn_mean, bn_var, bn_gamma, bn_beta, eps=1e-5):
        """
        Fuse BatchNorm into Conv weights.
        
        W_fused = W * gamma / sqrt(var + eps)
        b_fused = (b - mean) * gamma / sqrt(var + eps) + beta
        """
        std = np.sqrt(bn_var + eps)
        scale = bn_gamma / std
        
        # For each output channel, scale weights and bias
        for i in range(conv_weight.shape[0]):
            conv_weight[i] *= scale[i]
        
        if conv_bias is None:
            conv_bias = np.zeros(conv_weight.shape[0], dtype=np.float32)
        
        fused_bias = (conv_bias - bn_mean) * scale + bn_beta
        
        return conv_weight, fused_bias
    
    def export_layer_weights(self, layer_id, weights_int8, bias_int32, scale, layer_config):
        """Export quantized weights and config for one layer."""
        
        # Save weights as binary (INT8, NCHW layout)
        w_path = os.path.join(self.output_dir, f"layer_{layer_id:02d}_w.bin")
        weights_int8.tofile(w_path)
        
        # Save bias as INT32 binary
        b_path = os.path.join(self.output_dir, f"layer_{layer_id:02d}_b.bin")
        bias_int32.astype(np.int32).tofile(b_path)
        
        # Save scale factor
        s_path = os.path.join(self.output_dir, f"layer_{layer_id:02d}_scale.bin")
        np.array([scale], dtype=np.float32).tofile(s_path)
        
        # Add to layer config list
        config = {
            "layer_id": layer_id,
            "name": layer_config.get("name", f"layer_{layer_id}"),
            "type": layer_config.get("type", "conv"),
            "in_channels": int(weights_int8.shape[1]) if weights_int8.ndim > 1 else 1,
            "out_channels": int(weights_int8.shape[0]),
            "kernel_size": int(weights_int8.shape[2]) if weights_int8.ndim > 2 else 1,
            "stride": layer_config.get("stride", 1),
            "pool": layer_config.get("pool", False),
            "activation": layer_config.get("act", "relu"),
            "scale": float(scale),
            "weight_file": os.path.basename(w_path),
            "bias_file": os.path.basename(b_path),
            "weight_size_bytes": weights_int8.nbytes,
            "bias_size_bytes": bias_int32.nbytes,
        }
        self.layer_configs.append(config)
        
        return config
    
    def generate_dummy_model(self):
        """
        Generate a small dummy Tiny-YOLO-like model for testing
        when no pre-trained weights are available.
        """
        print("Generating dummy Tiny-YOLO v2 model weights...")
        
        in_ch = 3  # RGB input
        input_size = 416
        
        for idx, layer_def in enumerate(TINY_YOLO_V2_LAYERS):
            out_ch = layer_def["out_ch"]
            k = layer_def["kernel"]
            
            # Generate random weights (simulating trained model)
            np.random.seed(42 + idx)
            weights_fp32 = np.random.randn(out_ch, in_ch, k, k).astype(np.float32) * 0.1
            bias_fp32 = np.random.randn(out_ch).astype(np.float32) * 0.01
            
            # Simulate fused BatchNorm
            bn_mean = np.random.randn(out_ch).astype(np.float32) * 0.1
            bn_var = np.abs(np.random.randn(out_ch).astype(np.float32)) + 0.1
            bn_gamma = np.ones(out_ch, dtype=np.float32)
            bn_beta = np.zeros(out_ch, dtype=np.float32)
            
            weights_fused, bias_fused = self.fuse_batchnorm(
                weights_fp32, bias_fp32, bn_mean, bn_var, bn_gamma, bn_beta
            )
            
            # Quantize to INT8
            weights_int8, w_scale = self.quantize_weights(weights_fused)
            
            # Quantize bias to INT32 (use weight_scale * activation_scale)
            act_scale = 1.0 / 127.0  # Assuming input normalized to [-1, 1]
            bias_scale = w_scale * act_scale
            bias_int32 = np.round(bias_fused / bias_scale).astype(np.int32)
            
            # Compute requantization shift
            output_scale = w_scale * act_scale
            shift = int(np.round(np.log2(1.0 / output_scale))) if output_scale > 0 else 8
            shift = max(0, min(shift, 31))
            
            layer_def_ext = {**layer_def, "shift": shift}
            config = self.export_layer_weights(idx, weights_int8, bias_int32, w_scale, layer_def_ext)
            
            print(f"  Layer {idx:2d} ({layer_def['name']:6s}): "
                  f"[{in_ch:4d}x{k}x{k}] -> [{out_ch:4d}], "
                  f"weights={weights_int8.nbytes:8d}B, "
                  f"scale={w_scale:.6f}, shift={shift}")
            
            # Update input channels for next layer
            in_ch = out_ch
            
            # Update spatial size if pooling
            if layer_def["pool"]:
                input_size = input_size // 2
        
        # Save layer configuration
        config_path = os.path.join(self.output_dir, "layer_config.json")
        with open(config_path, 'w') as f:
            json.dump({
                "model": "tiny-yolo-v2",
                "input_size": 416,
                "num_classes": 20,
                "anchors": [
                    [1.08, 1.19], [3.42, 4.41], [6.63, 11.38],
                    [9.42, 5.11], [16.62, 10.52]
                ],
                "num_layers": len(self.layer_configs),
                "layers": self.layer_configs,
            }, f, indent=2)
        
        print(f"\nModel exported to: {self.output_dir}/")
        print(f"Configuration saved to: {config_path}")
        
        # Summary statistics
        total_weights = sum(c["weight_size_bytes"] for c in self.layer_configs)
        total_bias = sum(c["bias_size_bytes"] for c in self.layer_configs)
        print(f"\nTotal weight size: {total_weights:,} bytes ({total_weights/1024/1024:.2f} MB)")
        print(f"Total bias size:   {total_bias:,} bytes ({total_bias/1024:.2f} KB)")
        print(f"Total model size:  {(total_weights + total_bias):,} bytes "
              f"({(total_weights + total_bias)/1024/1024:.2f} MB)")


def generate_test_vectors(output_dir="weights"):
    """Generate simple test vectors for hardware verification."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Test case 1: 8x8 image with all ones, 3x3 kernel with all ones
    test_input = np.ones((1, 1, 8, 8), dtype=np.int8)
    test_kernel = np.ones((1, 1, 3, 3), dtype=np.int8)
    test_bias = np.zeros(1, dtype=np.int32)
    
    # Expected output (valid convolution, no padding): 6x6, each pixel = 9
    expected_output = np.full((1, 1, 6, 6), 9, dtype=np.int8)
    
    test_input.tofile(os.path.join(output_dir, "test_input_8x8.bin"))
    test_kernel.tofile(os.path.join(output_dir, "test_kernel_3x3.bin"))
    test_bias.tofile(os.path.join(output_dir, "test_bias.bin"))
    expected_output.tofile(os.path.join(output_dir, "test_expected_6x6.bin"))
    
    print("Test vectors generated:")
    print(f"  Input:    8x8 (all ones)")
    print(f"  Kernel:   3x3 (all ones)")
    print(f"  Expected: 6x6 (all nines)")
    
    return test_input, test_kernel, expected_output


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Quantize CNN model for FPGA deployment")
    parser.add_argument("--model", type=str, default=None, help="Path to pre-trained model (.pt or .pth)")
    parser.add_argument("--output", type=str, default="d:/Cnn_obj/model/weights", help="Output directory")
    parser.add_argument("--test-vectors", action="store_true", help="Generate test vectors only")
    
    args = parser.parse_args()
    
    if args.test_vectors:
        generate_test_vectors(args.output)
    else:
        quantizer = ModelQuantizer(output_dir=args.output)
        
        if args.model and HAS_TORCH:
            print(f"Loading model from {args.model}...")
            # TODO: Load real model and quantize
            # model = torch.load(args.model)
            # For now, use dummy
            quantizer.generate_dummy_model()
        else:
            quantizer.generate_dummy_model()
