"""
Post-processing Utilities for YOLO Object Detection
Project: CNN Accelerator for PYNQ Z2
Description: Decode YOLO output grid, apply Non-Maximum Suppression (NMS),
             and draw bounding boxes.
"""

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# PASCAL VOC class names (20 classes)
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# Tiny-YOLO v2 anchors (5 anchors for VOC)
TINY_YOLO_ANCHORS = [
    (1.08, 1.19), (3.42, 4.41), (6.63, 11.38),
    (9.42, 5.11), (16.62, 10.52)
]

# Colors for bounding boxes (per class)
BOX_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
    (0, 255, 128), (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
]


def sigmoid(x):
    """Numerically stable sigmoid function."""
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    """Softmax function."""
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def decode_yolo_output(raw_output, input_size=416, num_classes=20, 
                        anchors=None, confidence_threshold=0.3):
    """
    Decode raw YOLO output tensor into bounding boxes.
    
    Args:
        raw_output: raw network output, shape depends on grid size
                    For Tiny-YOLO v2: (grid_h, grid_w, num_anchors*(5+num_classes))
        input_size: original input image size (416)
        num_classes: number of object classes  
        anchors: anchor box dimensions
        confidence_threshold: minimum confidence to keep a detection
    
    Returns:
        detections: list of dicts with keys: 
                    'bbox' (x1,y1,x2,y2), 'confidence', 'class_id', 'class_name'
    """
    if anchors is None:
        anchors = TINY_YOLO_ANCHORS
    
    num_anchors = len(anchors)
    
    # Determine grid size from output shape
    if raw_output.ndim == 1:
        # Flatten output: need to reshape
        total_elements = len(raw_output)
        per_cell = num_anchors * (5 + num_classes)
        grid_size = int(np.sqrt(total_elements / per_cell))
        if grid_size * grid_size * per_cell != total_elements:
            # Try common grid size: 13 for 416 input
            grid_size = input_size // 32
        raw_output = raw_output.reshape(grid_size, grid_size, per_cell)
    
    grid_h, grid_w = raw_output.shape[:2]
    
    # Reshape to (grid_h, grid_w, num_anchors, 5+num_classes)
    output = raw_output.reshape(grid_h, grid_w, num_anchors, 5 + num_classes)
    
    # Dequantize if INT8 (scale back to float)
    if output.dtype == np.int8:
        output = output.astype(np.float32) / 127.0 * 10.0  # Approximate scaling
    else:
        output = output.astype(np.float32)
    
    detections = []
    
    for cy in range(grid_h):
        for cx in range(grid_w):
            for a in range(num_anchors):
                # Extract box parameters
                tx, ty, tw, th, to = output[cy, cx, a, :5]
                class_probs = output[cy, cx, a, 5:]
                
                # Decode box center (sigmoid + grid offset)
                bx = (sigmoid(tx) + cx) / grid_w
                by = (sigmoid(ty) + cy) / grid_h
                
                # Decode box size (exp + anchor)
                bw = np.exp(np.clip(tw, -10, 10)) * anchors[a][0] / grid_w
                bh = np.exp(np.clip(th, -10, 10)) * anchors[a][1] / grid_h
                
                # Object confidence
                confidence = sigmoid(to)
                
                # Class probabilities
                class_probs = softmax(class_probs)
                class_id = np.argmax(class_probs)
                class_conf = class_probs[class_id]
                
                # Final score
                score = confidence * class_conf
                
                if score >= confidence_threshold:
                    # Convert to pixel coordinates (x1, y1, x2, y2)
                    x1 = int((bx - bw / 2) * input_size)
                    y1 = int((by - bh / 2) * input_size)
                    x2 = int((bx + bw / 2) * input_size)
                    y2 = int((by + bh / 2) * input_size)
                    
                    # Clip to image bounds
                    x1 = max(0, min(x1, input_size - 1))
                    y1 = max(0, min(y1, input_size - 1))
                    x2 = max(0, min(x2, input_size - 1))
                    y2 = max(0, min(y2, input_size - 1))
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': float(score),
                        'class_id': int(class_id),
                        'class_name': VOC_CLASSES[class_id] if class_id < len(VOC_CLASSES) else f"class_{class_id}",
                    })
    
    return detections


def non_maximum_suppression(detections, iou_threshold=0.45):
    """
    Apply Non-Maximum Suppression to remove overlapping boxes.
    
    Args:
        detections: list of detection dicts
        iou_threshold: IoU threshold for suppression
    
    Returns:
        filtered: list of detections after NMS
    """
    if len(detections) == 0:
        return []
    
    # Sort by confidence (descending)
    detections = sorted(detections, key=lambda d: d['confidence'], reverse=True)
    
    filtered = []
    
    while len(detections) > 0:
        best = detections[0]
        filtered.append(best)
        detections = detections[1:]
        
        remaining = []
        for det in detections:
            iou = compute_iou(best['bbox'], det['bbox'])
            if iou < iou_threshold or det['class_id'] != best['class_id']:
                remaining.append(det)
        
        detections = remaining
    
    return filtered


def compute_iou(box1, box2):
    """
    Compute Intersection over Union between two boxes.
    
    Args:
        box1, box2: tuples of (x1, y1, x2, y2)
    
    Returns:
        iou: float between 0 and 1
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def draw_detections(image, detections, show_confidence=True):
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image: numpy array (H, W, 3) RGB
        detections: list of detection dicts from decode + NMS
        show_confidence: whether to show confidence score
    
    Returns:
        annotated: image with drawn boxes
    """
    annotated = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        class_id = det['class_id']
        class_name = det['class_name']
        conf = det['confidence']
        
        color = BOX_COLORS[class_id % len(BOX_COLORS)]
        
        if HAS_CV2:
            # Draw rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}"
            if show_confidence:
                label += f" {conf:.2f}"
            
            # Label background
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - text_h - 8), (x1 + text_w + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # Simple drawing without OpenCV (just mark corners)
            thickness = 2
            annotated[y1:y1+thickness, x1:x2] = color
            annotated[y2-thickness:y2, x1:x2] = color
            annotated[y1:y2, x1:x1+thickness] = color
            annotated[y1:y2, x2-thickness:x2] = color
    
    return annotated


def postprocess(raw_output, input_size=416, conf_threshold=0.3, nms_threshold=0.45):
    """
    Full post-processing pipeline: decode → NMS → return detections.
    
    Args:
        raw_output: raw network output (INT8 or float)
        input_size: model input size
        conf_threshold: confidence threshold
        nms_threshold: NMS IoU threshold
    
    Returns:
        detections: list of filtered detection dicts
    """
    # Decode YOLO output
    detections = decode_yolo_output(
        raw_output, 
        input_size=input_size,
        confidence_threshold=conf_threshold
    )
    
    # Apply NMS
    detections = non_maximum_suppression(detections, iou_threshold=nms_threshold)
    
    return detections
