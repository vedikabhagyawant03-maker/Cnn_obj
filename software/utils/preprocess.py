"""
Image Preprocessing Utilities
Project: CNN Accelerator for PYNQ Z2
Description: Resize, normalize, and quantize images for CNN input.
"""

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def preprocess_image(image, target_size=416, keep_aspect=True):
    """
    Preprocess image for Tiny-YOLO v2 inference.
    
    Args:
        image: numpy array (H, W, 3) BGR uint8 or RGB uint8
        target_size: target spatial dimension (416 for YOLO)
        keep_aspect: if True, letterbox resize preserving aspect ratio
    
    Returns:
        processed: INT8 numpy array, shape (3, target_size, target_size), CHW format
    """
    if image is None:
        raise ValueError("Input image is None")
    
    h, w = image.shape[:2]
    
    if keep_aspect:
        # Letterbox resize (preserve aspect ratio, pad with gray)
        scale = min(target_size / h, target_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        if HAS_CV2:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            # Simple nearest-neighbor resize without OpenCV
            resized = _resize_nearest(image, new_h, new_w)
        
        # Create canvas and paste centered
        canvas = np.full((target_size, target_size, 3), 128, dtype=np.uint8)
        pad_h = (target_size - new_h) // 2
        pad_w = (target_size - new_w) // 2
        canvas[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        processed = canvas
    else:
        if HAS_CV2:
            processed = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        else:
            processed = _resize_nearest(image, target_size, target_size)
    
    # Normalize to [0, 1] then scale to INT8 range [-128, 127]
    # Formula: int8_val = round(pixel / 255.0 * 254 - 127)
    processed_float = processed.astype(np.float32) / 255.0
    processed_int8 = np.round(processed_float * 254 - 127).astype(np.int8)
    
    # Convert HWC -> CHW (channel-first for hardware)
    processed_int8 = processed_int8.transpose(2, 0, 1)  # (3, H, W)
    
    return processed_int8


def _resize_nearest(image, new_h, new_w):
    """Simple nearest-neighbor resize without OpenCV."""
    h, w = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    
    row_indices = (np.arange(new_h) * h / new_h).astype(int)
    col_indices = (np.arange(new_w) * w / new_w).astype(int)
    
    row_indices = np.clip(row_indices, 0, h - 1)
    col_indices = np.clip(col_indices, 0, w - 1)
    
    return image[np.ix_(row_indices, col_indices)]


def load_image(path):
    """Load image from file."""
    if HAS_CV2:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {path}")
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    else:
        # Try PIL as fallback
        try:
            from PIL import Image
            img = np.array(Image.open(path).convert("RGB"))
            return img
        except ImportError:
            raise ImportError("Neither OpenCV nor PIL is available for image loading")


def create_test_image(size=416):
    """Create a simple test image for verification."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    
    # Draw some colored rectangles
    img[50:150, 50:200] = [255, 0, 0]    # Red rectangle
    img[200:350, 100:300] = [0, 255, 0]  # Green rectangle
    img[100:250, 250:400] = [0, 0, 255]  # Blue rectangle
    
    return img
