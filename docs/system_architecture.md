# System Architecture — CNN Accelerator on PYNQ Z2

## 1. High-Level System Block Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        PYNQ Z2 Board                            │
│                                                                 │
│  ┌──────────────────────────┐   ┌────────────────────────────┐  │
│  │     ARM PS (Cortex-A9)   │   │   FPGA PL (100 MHz)        │  │
│  │                          │   │                            │  │
│  │  ┌────────┐ ┌─────────┐ │   │  ┌──────────────────────┐  │  │
│  │  │ OpenCV │ │Preprocess│ │   │  │   CNN Accelerator    │  │  │
│  │  │ Camera │→│ Resize   │ │   │  │                      │  │  │
│  │  │ Capture│ │Normalize │ │   │  │ S_AXIS → Line Buf →  │  │  │
│  │  └────────┘ │ INT8 Q.  │ │   │  │ Conv PE (8×9 MACs) →│  │  │
│  │             └────┬──────┘ │   │  │ Activation (ReLU) → │  │  │
│  │                  │        │   │  │ Pooling (2×2 Max) → │  │  │
│  │             ┌────▼──────┐ │   │  │ → M_AXIS            │  │  │
│  │             │  DMA Ctrl │◄├───┤──│ AXI-Lite Ctrl Regs  │  │  │
│  │             │  (PYNQ    │ │   │  └──────────────────────┘  │  │
│  │             │  Python)  │ │   │                            │  │
│  │             └────┬──────┘ │   │  ┌──────────────────────┐  │  │
│  │                  │        │   │  │     AXI DMA          │  │  │
│  │             ┌────▼──────┐ │   │  │  MM2S ←→ S2MM        │  │  │
│  │             │  Post-    │ │   │  └──────────────────────┘  │  │
│  │             │  process  │ │   │                            │  │
│  │             │  NMS +    │ │   └────────────────────────────┘  │
│  │             │  BBox     │ │                                   │
│  │             └────┬──────┘ │   ┌────────────────────────────┐  │
│  │                  │        │   │        DDR3 512 MB         │  │
│  │             ┌────▼──────┐ │   │  Weights | Input | Output  │  │
│  │             │  Display  │ │   └────────────────────────────┘  │
│  │             └───────────┘ │                                   │
│  └──────────────────────────┘                                   │
└─────────────────────────────────────────────────────────────────┘
```

## 2. AXI-Lite Register Map

| Offset | Name        | R/W | Description                          |
|--------|-------------|-----|--------------------------------------|
| 0x00   | CTRL        | R/W | bit[0]=start, bit[1]=load_weights    |
| 0x04   | STATUS      | R   | bit[0]=idle, bit[1]=done             |
| 0x08   | IMG_W       | R/W | Input feature map width              |
| 0x0C   | IMG_H       | R/W | Input feature map height             |
| 0x10   | IN_CH       | R/W | Input channels (current tile)        |
| 0x14   | OUT_CH      | R/W | Output channels (current tile)       |
| 0x18   | STRIDE      | R/W | Convolution stride (1 or 2)          |
| 0x1C   | POOL_EN     | R/W | 0=bypass, 1=max pool 2×2             |
| 0x20   | ACT_MODE    | R/W | 0=none, 1=ReLU, 2=LeakyReLU          |
| 0x24   | SHIFT       | R/W | Requantization right-shift amount    |
| 0x28   | NUM_PIXELS  | R/W | Total input pixels for current layer |

## 3. Data Flow (Per-Layer Execution)

```
Step 1: PS loads weights for layer N via AXI-Stream (CTRL.load_weights=1)
Step 2: PS configures layer params via AXI-Lite registers
Step 3: PS sets CTRL.start=1, CTRL.load_weights=0
Step 4: PS initiates DMA MM2S transfer (DDR → FPGA input)
Step 5: PS initiates DMA S2MM transfer (FPGA output → DDR)
Step 6: CNN core processes: Line Buffer → Conv PE → Activation → Pooling
Step 7: PS polls STATUS.done or waits for interrupt
Step 8: PS reads output feature map from DDR
Step 9: Repeat for next layer
```

## 4. CNN Compute Pipeline Timing

```
Clock Cycle:  1  2  3  4  5  6  7  8  ...
Line Buffer:  p0 p1 p2 p3 p4 p5 ...
              ↓  ↓  ↓
Conv PE:         M0 A0 O0 M1 A1 O1 ...     (M=multiply, A=accumulate, O=output)
              ↓  ↓  ↓
Activation:            a0    a1    a2 ...
Pooling:                  [accumulate 2×2]  p0    p1 ...

Pipeline latency: 5 cycles (line buffer fill + 3-stage PE + activation)
Throughput: 1 output pixel per clock after pipeline fills
```

## 5. Address Map (Vivado Block Design)

| IP Block             | Base Address  | Range   |
|----------------------|---------------|---------|
| AXI DMA              | 0x4040_0000   | 64 KB   |
| CNN Accelerator      | 0x43C0_0000   | 64 B    |
| DDR3 (via HP0)       | 0x0000_0000   | 512 MB  |

## 6. Model: Tiny-YOLO v2 (Quantized INT8)

| Layer | Type      | Input       | Output      | Pool | Activation |
|-------|-----------|-------------|-------------|------|------------|
| 0     | Conv 3×3  | 3×416×416   | 16×416×416  | 2×2  | LeakyReLU  |
| 1     | Conv 3×3  | 16×208×208  | 32×208×208  | 2×2  | LeakyReLU  |
| 2     | Conv 3×3  | 32×104×104  | 64×104×104  | 2×2  | LeakyReLU  |
| 3     | Conv 3×3  | 64×52×52    | 128×52×52   | 2×2  | LeakyReLU  |
| 4     | Conv 3×3  | 128×26×26   | 256×26×26   | 2×2  | LeakyReLU  |
| 5     | Conv 3×3  | 256×13×13   | 512×13×13   | 2×2  | LeakyReLU  |
| 6     | Conv 3×3  | 512×6×6     | 1024×6×6    | —    | LeakyReLU  |
| 7     | Conv 3×3  | 1024×6×6    | 1024×6×6    | —    | LeakyReLU  |
| 8     | Conv 1×1  | 1024×6×6    | 125×6×6     | —    | Linear     |

**Output format**: 13×13 grid × 5 anchors × (5 + 20 classes) = 125 per cell
