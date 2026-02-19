"""
Real-Time Object Detection Application
Project: CNN Accelerator for PYNQ Z2
Description: Main application for running object detection using the 
             FPGA CNN accelerator. Supports camera, image, and video modes.
"""

import os
import sys
import time
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from software.utils.preprocess import preprocess_image, load_image, create_test_image
from software.utils.postprocess import postprocess, draw_detections
from software.overlay.cnn_driver import CNNAccelerator

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class ObjectDetector:
    """Real-time object detection using FPGA CNN accelerator."""
    
    def __init__(self, bitstream=None, model_config=None, simulate=False):
        """
        Initialize detector.
        
        Args:
            bitstream: Path to FPGA bitstream (.bit)
            model_config: Path to model layer_config.json
            simulate: Run in simulation mode
        """
        self.accel = CNNAccelerator(
            bitstream_path=bitstream,
            simulation=simulate or bitstream is None
        )
        
        if model_config and os.path.exists(model_config):
            self.accel.load_model(model_config)
            self.input_size = self.accel.model_info.get("input_size", 416)
        else:
            print("WARNING: No model config specified. Using defaults.")
            self.input_size = 416
        
        self.frame_count = 0
        self.total_time = 0
        self.fps = 0
    
    def detect(self, image, conf_threshold=0.3, nms_threshold=0.45):
        """
        Run object detection on a single image.
        
        Args:
            image: numpy array (H, W, 3) RGB uint8
            conf_threshold: confidence threshold
            nms_threshold: NMS IoU threshold
        
        Returns:
            detections: list of detection dicts
            inference_time_ms: inference time in ms
        """
        # Preprocess
        input_int8 = preprocess_image(image, target_size=self.input_size)
        
        # Run inference
        t_start = time.perf_counter()
        raw_output, hw_time = self.accel.run_inference(input_int8)
        t_end = time.perf_counter()
        
        inference_time = (t_end - t_start) * 1000
        
        # Post-process
        detections = postprocess(
            raw_output, 
            input_size=self.input_size,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold
        )
        
        # Update FPS counter
        self.frame_count += 1
        self.total_time += inference_time
        self.fps = 1000.0 / (self.total_time / self.frame_count)
        
        return detections, inference_time
    
    def run_camera(self, camera_id=0, conf_threshold=0.3, display=True):
        """
        Run live camera detection.
        
        Args:
            camera_id: camera device ID (0 for default)
            conf_threshold: confidence threshold
            display: show output window
        """
        if not HAS_CV2:
            print("ERROR: OpenCV required for camera mode.")
            return
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"ERROR: Could not open camera {camera_id}")
            return
        
        print(f"Camera opened. Press 'q' to quit.")
        print(f"Input resolution: {int(cap.get(3))}x{int(cap.get(4))}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect
            detections, inf_time = self.detect(frame_rgb, conf_threshold=conf_threshold)
            
            # Draw results
            result = draw_detections(frame_rgb, detections)
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            
            # Add FPS overlay
            fps_text = f"FPS: {self.fps:.1f} | Inference: {inf_time:.1f}ms"
            cv2.putText(result_bgr, fps_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Add detection count
            det_text = f"Detections: {len(detections)}"
            cv2.putText(result_bgr, det_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if display:
                cv2.imshow("CNN Object Detection (PYNQ Z2)", result_bgr)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    cv2.imwrite("detection_output.jpg", result_bgr)
                    print("Frame saved to detection_output.jpg")
        
        cap.release()
        if display:
            cv2.destroyAllWindows()
        
        print(f"\nSession stats:")
        print(f"  Total frames: {self.frame_count}")
        print(f"  Average FPS:  {self.fps:.1f}")
    
    def run_image(self, input_path, output_path=None, conf_threshold=0.3):
        """
        Run detection on a single image.
        
        Args:
            input_path: path to input image
            output_path: path to save output (optional)
            conf_threshold: confidence threshold
        """
        print(f"Loading image: {input_path}")
        image = load_image(input_path)
        
        print(f"Image size: {image.shape[1]}x{image.shape[0]}")
        print(f"Running detection...")
        
        detections, inf_time = self.detect(image, conf_threshold=conf_threshold)
        
        print(f"\nResults:")
        print(f"  Inference time: {inf_time:.1f} ms")
        print(f"  Detections: {len(detections)}")
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            print(f"    [{i}] {det['class_name']} ({det['confidence']:.2f}) "
                  f"at ({x1},{y1})-({x2},{y2})")
        
        # Draw and save
        result = draw_detections(image, detections)
        
        if output_path:
            if HAS_CV2:
                result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
                cv2.imwrite(output_path, result_bgr)
            else:
                try:
                    from PIL import Image
                    Image.fromarray(result).save(output_path)
                except ImportError:
                    pass
            print(f"  Output saved to: {output_path}")
        
        return detections
    
    def run_video(self, input_path, output_path=None, conf_threshold=0.3):
        """
        Run detection on a video file.
        
        Args:
            input_path: path to input video
            output_path: path to save output video
            conf_threshold: confidence threshold
        """
        if not HAS_CV2:
            print("ERROR: OpenCV required for video mode.")
            return
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"ERROR: Could not open video: {input_path}")
            return
        
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {fps_in:.1f} FPS, {total_frames} frames")
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections, inf_time = self.detect(frame_rgb, conf_threshold=conf_threshold)
            result = draw_detections(frame_rgb, detections)
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            
            # Add overlay
            cv2.putText(result_bgr, f"FPS: {self.fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            if writer:
                writer.write(result_bgr)
            
            if self.frame_count % 30 == 0:
                print(f"  Frame {self.frame_count}/{total_frames} "
                      f"({self.fps:.1f} FPS, {inf_time:.1f}ms)")
        
        cap.release()
        if writer:
            writer.release()
            print(f"Output saved to: {output_path}")
        
        print(f"\nProcessing complete:")
        print(f"  Total frames: {self.frame_count}")
        print(f"  Average FPS:  {self.fps:.1f}")


def main():
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection using FPGA CNN Accelerator"
    )
    parser.add_argument("--mode", type=str, default="image",
                       choices=["camera", "image", "video", "test"],
                       help="Detection mode")
    parser.add_argument("--input", type=str, default=None,
                       help="Input image/video path")
    parser.add_argument("--output", type=str, default=None,
                       help="Output image/video path")
    parser.add_argument("--bitstream", type=str, default=None,
                       help="Path to FPGA bitstream")
                       default=os.path.join(os.path.dirname(__file__), "..", "..", "model", "weights", "layer_config.json"),
                       help="Path to model config")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera device ID")
    parser.add_argument("--confidence", type=float, default=0.3,
                       help="Confidence threshold")
    parser.add_argument("--simulate", action="store_true",
                       help="Run in simulation mode")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ObjectDetector(
        bitstream=args.bitstream,
        model_config=args.model,
        simulate=args.simulate
    )
    
    if args.mode == "camera":
        detector.run_camera(
            camera_id=args.camera,
            conf_threshold=args.confidence
        )
    
    elif args.mode == "image":
        if args.input is None:
            print("ERROR: --input required for image mode")
            return
        detector.run_image(
            input_path=args.input,
            output_path=args.output or "output_detected.jpg",
            conf_threshold=args.confidence
        )
    
    elif args.mode == "video":
        if args.input is None:
            print("ERROR: --input required for video mode")
            return
        detector.run_video(
            input_path=args.input,
            output_path=args.output or "output_detected.mp4",
            conf_threshold=args.confidence
        )
    
    elif args.mode == "test":
        print("Running test with synthetic image...")
        test_img = create_test_image(416)
        detections, inf_time = detector.detect(test_img)
        print(f"Test complete: {len(detections)} detections, {inf_time:.1f}ms")


if __name__ == "__main__":
    main()
