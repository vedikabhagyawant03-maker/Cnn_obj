# User Manual: CNN Accelerator for PYNQ Z2

### 1. Hardware Setup
1.  **Preparation**: Ensure your PYNQ Z2 board is powered by a 12V DC adapter or USB (set jumper to REG or USB accordingly).
2.  **SD Card**: Flash the PYNQ v3.0.1 (or compatible) image onto a MicroSD card.
3.  **Network**: Connect the board to your network via Ethernet or use a WiFi dongle.
4.  **Boot**: Insert the SD card and power on the board. Wait for the LD4 and LD5 LEDs to flash and stay on.

### 2. File Deployment
To run the project, upload the following folders to `/home/xilinx/jupyter_notebooks/cnn_obj/`:
- `software/` (Required: Overlay driver and app scripts)
- `model/weights/` (Required: Quantized INT8 weights and config)
- `hardware/overlay/` (Place your `.bit` and `.hwh` files here)

### 3. Running the Demo
Access the board via SSH or Jupyter Terminal and navigate to the project folder.

#### 3.1 Verify Hardware (Simulation Mode)
If you don't have the hardware overlay ready, you can still test the software pipeline:
```bash
python3 software/app/detect.py --mode image --input media/test_image.jpg --simulate
```

#### 3.2 Real-Time Detection (Camera Mode)
Connect a USB Webcam to the PYNQ Z2 board:
```bash
python3 software/app/detect.py --mode camera --bitstream hardware/overlay/cnn_accel.bit
```

#### 3.3 Benchmarking
To compare FPGA performance vs ARM CPU:
```bash
python3 software/app/benchmark.py
```

### 4. Troubleshooting
- **Memory Error**: Ensure no other large notebooks/processes are running on the PYNQ to free up CMA memory.
- **DMA Timeout**: Verify that the `.bit` and `.hwh` file names match exactly (e.g., `cnn_accel.bit` and `cnn_accel.hwh`).
- **Missing OpenCV**: Use `pip install opencv-python-headless` if running in a minimal environment.

### 5. Contact Information
For technical queries, please reach out via the official Bharat AI Challenge student portal.
