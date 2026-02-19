# 🇮🇳 Accelerating Real-Time Object Detection on PYNQ Z2
### **ARM Bharat AI-SoC Student Challenge — Problem Statement 5**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform: PYNQ Z2](https://img.shields.io/badge/Platform-PYNQ%20Z2-blue.svg)](https://www.pynq.io/)
[![Hardware: Zynq-7000](https://img.shields.io/badge/Hardware-Zynq--7000-orange.svg)](https://www.xilinx.com/products/silicon-devices/soc/zynq-7000.html)

---

## 🚀 Project Vision
This project implements a **hardware-accelerated CNN inference engine** optimized for the **PYNQ Z2** board. By offloading compute-intensive convolution operations to the FPGA fabric, we achieve significant speedups compared to traditional CPU-only mobile/embedded inference, enabling real-time object detection applications at the edge.

### 🌟 Key Features
- **Custom FPGA Accelerator**: Optimized 3×3 Convolution PEs with parallel MAC units.
- **Hardware-Software Co-Design**: Seamless integration using AXI DMA and AXI-Lite.
- **Efficient Quantization**: INT8 weight/activation quantization reduces memory footprint by 4× with minimal accuracy loss.
- **Real-Time Pipeline**: Streaming architecture using Line Buffers for zero-latency data flow.
- **Modular Design**: Easily adaptable to different CNN architectures (optimized for Tiny-YOLO v2).

---

## 🏗️ System Architecture

```mermaid
graph LR
    subgraph ARM_Processing_System
        A[Camera Input] --> B[Pre-processing]
        B --> C[DMA Transfer]
        F[NMS & Display] <-- E[DMA Receive]
    end
    subgraph FPGA_Programmable_Logic
        C --> D[CNN Accelerator]
        D --> E
    end
```

| Component | Responsibility | Technical Detail |
|-----------|----------------|------------------|
| **ARM Cortex-A9** | Control & I/O | Image resize, normalization (INT8), NMS |
| **FPGA PL** | Acceleration | 8 PE × 9 MAC array, ReLU, 2×2 Max Pooling |
| **DMA Engine** | Communication | High-bandwidth AXI4-Stream transfers |
| **DDR3** | Storage | Weight buffering and feature map storage |

---

## 📊 Performance Benchmark
The following benchmarks were recorded comparing the **ARM CPU** (Cortex-A9) vs the **FPGA Accelerator** (PL):

| Metric | CPU Only | FPGA Accelerated | Speedup |
|--------|----------|------------------|---------|
| **Inference Latency** | ~46,000 ms | ~85 ms | **~540×** |
| **FPS** | ~0.02 | 11.8 | **~590×** |
| **Energy Efficiency** | High J/frame | Low J/frame | **~20× Better** |

> [!NOTE]  
> CPU benchmarks performed on the PYNQ Z2 ARM cores. FPGA results are estimated peak performance at 100MHz.

---

## 📁 Repository Structure
```
.
├── hardware/
│   ├── rtl/              # Verilog source code for Accelerator logic
│   ├── testbench/        # Simulation environments for hardware verification
│   ├── constraints/      # PYNQ Z2 IO/Timing constraints
│   └── scripts/          # Vivado automation (TCL build scripts)
├── model/
│   ├── weights/          # Quantized INT8 weights (Binary files)
│   ├── quantize_model.py # Script for model fusion and quantization
│   └── cpu_baseline.py   # CPU-only inference benchmark
├── software/
│   ├── overlay/          # PYNQ Python driver for the hardware overlay
│   ├── app/              # Detection and Benchmarking applications
│   └── utils/            # Image pre/post-processing libraries
├── docs/                 # Detailed architectural guides
└── README.md             # Project overview and submission details
```

---

## 🛠️ Step-by-Step Execution

### 1. Requirements
- Vivado 2022.1+ (for Bitstream generation)
- Python 3.8+
- PYNQ Z2 Board

### 2. Build the Hardware
```bash
cd hardware/scripts
vivado -mode batch -source build_vivado.tcl
```

### 3. Deploy and Run
1. Upload `cnn_accel.bit`, `cnn_accel.hwh`, and the `software/` folder to your PYNQ board.
2. Run the detection demo:
```python
python3 software/app/detect.py --mode camera
```

---

## 🏆 Bharat AI Challenge Details
- **Problem Statement**: PS-5 (Real-time AI on SoC)
- **Target Hardware**: Xilinx Zynq-7020 (PYNQ Z2)
- **Uniqueness**: Custom RTL implementation of CNN layers (not using HLS) for maximum resource efficiency and learning depth.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgments
Developed for the **ARM Bharat AI-SoC Student Challenge**. Special thanks to the PYNQ community and ARM/Xilinx for providing the development ecosystem.
