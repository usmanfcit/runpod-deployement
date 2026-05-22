import json
import os
import time
import base64
from io import BytesIO
import torch
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from rfdetr import RFDETRLarge
from ultralytics import SAM
from scipy.signal import savgol_filter
from scipy.ndimage import binary_fill_holes, binary_dilation
from skimage.morphology import convex_hull_image
import warnings
import runpod

warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release")

# Configuration
PROCESSING_HEIGHT = 1024  # Height for processing (better quality)

# Your class names
CLASS_NAMES = [
    "furniture-ZHtB-hQD1-chaise--tR4f",
    "2-seater-sofa",
    "3-seater-sofa",
    "art-canvas",
    "bed",
    "bedspread",
    "candle",
    "carpet",
    "center-table",
    "chair",
    "chaise-lounge",
    "chandelier",
    "coffee-maker",
    "comforter",
    "console",
    "cooking-appliance",
    "cooking-pot",
    "cup",
    "decorative-hanger",
    "dining-table",
    "dressing-table",
    "dumbbell",
    "floor-stand",
    "flower",
    "flower-pot-and-plant",
    "food-processor",
    "l-shape-sofa",
    "lampshade",
    "laundry-basket",
    "lighting",
    "mattresses",
    "office-chair",
    "office-table",
    "outdoor-lighting",
    "pendant-lighting",
    "pillow",
    "plate",
    "service-table",
    "serving-utensil-and-tray",
    "shelve",
    "side-table",
    "sofa",
    "stationary-bike",
    "statue-and-antique",
    "storage-box",
    "treadmill",
    "tv-table",
    "vase",
    "wall-clock",
    "wall-lighting",
    "wardrobe",
    "weight-bench-adjustable",
    "weight-bench-flat"
]

CLASS_NAMES_DICT = {i: name for i, name in enumerate(CLASS_NAMES)}

# Global variables for models (loaded once)
rf_detr_model = None
sam_model = None

def initialize_models():
    """Initialize models once at startup"""
    global rf_detr_model, sam_model
    
    print("🔄 Loading RF-DETR model...")
    rf_detr_model = RFDETRLarge(pretrain_weights="/app/models/checkpoint_best_ema.pth")
    
    print("🔄 Loading SAM model...")
    sam_model = SAM("/app/models/sam2.1_b.pt")  # SAM 2.1 Base
    
    # Move models to GPU if available
    if torch.cuda.is_available():
        try:
            if hasattr(rf_detr_model, 'model'):
                rf_detr_model.model = rf_detr_model.model.cuda()
                print("✅ RF-DETR model moved to GPU")
        except Exception as e:
            print(f"⚠️ Could not move RF-DETR to GPU: {e}")
        
        try:
            sam_model.model = sam_model.model.cuda()
            print("✅ SAM model moved to GPU")
        except Exception as e:
            print(f"⚠️ Could not move SAM to GPU: {e}")
    
    print("✅ Models initialized successfully")

def ensure_numpy_array(data):
    """Convert various data types to numpy array efficiently"""
    if isinstance(data, np.ndarray):
        return data
    elif isinstance(data, list):
        if not data:
            return np.array([])
        # Check if list contains numpy arrays
        if isinstance(data[0], np.ndarray):
            # Use np.stack for list of arrays, or return single array
            return np.stack(data) if len(data) > 1 else data[0]
        else:
            # Regular list of values
            return np.array(data)
    elif hasattr(data, 'cpu'):  # PyTorch tensor
        return data.cpu().numpy()
    elif hasattr(data, 'numpy'):  # Has numpy method
        return data.numpy()
    else:
        return np.array(data)

def resize_image_for_processing(image, processing_height=PROCESSING_HEIGHT):
    """Resize image for processing while maintaining aspect ratio"""
    width, height = image.size
    if height <= processing_height:
        return image, 1.0  # No resize needed, scale factor is 1
    
    # Calculate new dimensions maintaining aspect ratio
    scale_factor = processing_height / height
    new_width = int(width * scale_factor)
    new_height = processing_height
    
    # Use high-quality resize
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return resized, scale_factor

def scale_coordinates_to_original(coordinates, processing_scale):
    """Scale coordinates from processing resolution back to original resolution"""
    if processing_scale == 1.0:
        return coordinates  # No scaling needed
    
    scale_factor = 1.0 / processing_scale
    scaled_coords = []
    
    for coord in coordinates:
        if isinstance(coord, list) and len(coord) == 2:
            scaled_x = coord[0] * scale_factor
            scaled_y = coord[1] * scale_factor
            scaled_coords.append([scaled_x, scaled_y])
    
    return scaled_coords

def scale_bbox_to_original(bbox, processing_scale):
    """Scale bounding box coordinates back to original resolution"""
    if processing_scale == 1.0:
        return bbox
    
    scale_factor = 1.0 / processing_scale
    return [
        bbox[0] * scale_factor,
        bbox[1] * scale_factor,
        bbox[2] * scale_factor,
        bbox[3] * scale_factor
    ]

def clamp_coordinates_to_image(coordinates, image_width, image_height):
    """Clamp coordinates to stay within image boundaries"""
    clamped = []
    for coord in coordinates:
        if isinstance(coord, list) and len(coord) == 2:
            x = max(0, min(coord[0], image_width - 1))
            y = max(0, min(coord[1], image_height - 1))
            clamped.append([x, y])
    return clamped

def get_multi_level_masks_improved(sam_model, image_np, bbox, processing_width, processing_height, 
                                  confidence_levels=[0.15]):
    """Get masks at multiple confidence levels with improved resolution handling and boundary clamping"""
    h, w = image_np.shape[:2]
    combined_mask = None
    
    # Convert bbox to numpy array if it's a list
    if isinstance(bbox, list):
        bbox = np.array(bbox)
    
    # Try different confidence levels and image sizes
    for conf in confidence_levels:
        for img_size in [1024]:  # Try different processing sizes
            try:
                if torch.cuda.is_available():
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        results = sam_model.predict(
                            source=image_np,
                            bboxes=bbox.reshape(1, -1) if len(bbox.shape) == 1 else bbox,
                            conf=conf,
                            iou=0.2,
                            imgsz=img_size,
                            retina_masks=True,
                            save=False,
                            verbose=False,
                            augment=True,
                            half=True,
                            device='cuda:0'
                        )
                else:
                    results = sam_model.predict(
                        source=image_np,
                        bboxes=bbox.reshape(1, -1) if len(bbox.shape) == 1 else bbox,
                        conf=conf,
                        iou=0.2,
                        imgsz=img_size,
                        retina_masks=True,
                        save=False,
                        verbose=False,
                        augment=True,
                        half=False,
                        device='cpu'
                    )
                
                if results and len(results) > 0 and hasattr(results[0], 'masks') and results[0].masks is not None:
                    mask = results[0].masks.data.cpu().numpy()[0]
                    
                    # High-quality resize to match processing image size
                    if mask.shape != (h, w):
                        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
                    
                    mask_binary = (mask > 0.5).astype(np.uint8)
                    
                    if combined_mask is None:
                        combined_mask = mask_binary
                    else:
                        # Union of masks
                        combined_mask = np.logical_or(combined_mask, mask_binary).astype(np.uint8)
                        
            except Exception as e:
                continue
    
    if combined_mask is not None:
        return (combined_mask * 255).astype(np.uint8)
    
    return None

def expand_mask_to_edges(mask, expansion_iterations=3):
    """Expand mask to capture complete object boundaries"""
    # Use morphological dilation to expand mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    expanded = cv2.dilate(mask, kernel, iterations=expansion_iterations)
    
    # Apply edge-aware filtering
    expanded = cv2.medianBlur(expanded, 5)
    
    return expanded

def fill_mask_completely(mask):
    """Fill all holes and gaps in the mask"""
    # First, fill holes using scipy
    filled = binary_fill_holes(mask > 127).astype(np.uint8) * 255
    
    # Find all contours
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        # Create a completely filled mask from the largest contour
        filled_mask = np.zeros_like(mask)
        # Fill all contours (not just the largest) for completeness
        cv2.drawContours(filled_mask, contours, -1, 255, -1)
    else:
        filled_mask = filled
    
    return filled_mask

def refine_mask_universal(mask, processing_width, processing_height):
    """Universal mask refinement for completeness and smoothness"""
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    
    # Step 1: Expand mask slightly to ensure completeness
    mask = expand_mask_to_edges(mask, expansion_iterations=1)
    
    # Step 2: Fill all holes and gaps
    mask = fill_mask_completely(mask)
    
    # Step 3: Strong smoothing while preserving shape
    # Edge-preserving filter
    mask = cv2.bilateralFilter(mask, 15, 80, 80)
    
    # Step 4: Morphological operations for smooth boundaries
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    
    # Close to ensure completeness
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large, iterations=1)
    
    # Step 5: Final smoothing passes
    mask = cv2.GaussianBlur(mask, (7, 7), 1.5)
    
    # Step 6: Clean threshold
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    return mask

def refine_mask_flat_objects(mask, processing_width, processing_height):
    """Minimal mask refinement for flat/rectangular objects like art-canvas and carpet.
    Uses smaller kernels and no expansion to preserve original shape without bulging."""
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    
    # Step 1: Fill holes only (NO expansion - this prevents bulging)
    mask = fill_mask_completely(mask)
    
    # Step 2: Light bilateral filter (smaller parameters)
    mask = cv2.bilateralFilter(mask, 9, 50, 50)
    
    # Step 3: Small morphological close to clean edges (5x5 instead of 15x15)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small, iterations=1)
    
    # Step 4: Light Gaussian blur
    mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
    
    # Step 5: Clean threshold
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    return mask

def smooth_contour_advanced(contour, smoothing_factor=0.005):
    """Advanced contour smoothing using multiple techniques"""
    points = contour.reshape(-1, 2).astype(np.float64)
    
    if len(points) < 10:
        return contour
    
    # Step 1: Resample points uniformly
    # Calculate cumulative distance
    distances = np.zeros(len(points))
    for i in range(1, len(points)):
        distances[i] = distances[i-1] + np.linalg.norm(points[i] - points[i-1])
    
    # Add closing distance
    total_distance = distances[-1] + np.linalg.norm(points[0] - points[-1])
    
    # Resample with more points for smoothness
    num_points = max(50, len(points))  # At least 50 points
    new_distances = np.linspace(0, total_distance, num_points, endpoint=False)
    
    # Interpolate
    from scipy.interpolate import interp1d
    
    # Wrap for closed contour
    points_wrapped = np.vstack([points, points[0]])
    distances_wrapped = np.append(distances, total_distance)
    
    # Create interpolation functions
    fx = interp1d(distances_wrapped, points_wrapped[:, 0], kind='cubic')
    fy = interp1d(distances_wrapped, points_wrapped[:, 1], kind='cubic')
    
    # Generate new points
    new_x = fx(new_distances)
    new_y = fy(new_distances)
    
    smooth_points = np.column_stack((new_x, new_y))
    
    # Step 2: Apply Savitzky-Golay filter
    window_length = min(15, len(smooth_points) if len(smooth_points) % 2 == 1 else len(smooth_points) - 1)
    window_length = max(7, window_length)
    
    x_smooth = savgol_filter(smooth_points[:, 0], window_length, 3, mode='wrap')
    y_smooth = savgol_filter(smooth_points[:, 1], window_length, 3, mode='wrap')
    
    final_points = np.column_stack((x_smooth, y_smooth)).astype(np.int32)
    
    return final_points.reshape(-1, 1, 2)

def mask_to_polygon_complete(mask, processing_width, processing_height, class_name=None):
    """Convert mask to polygon with focus on completeness, smoothness, and boundary compliance.
    
    Args:
        mask: Binary mask
        processing_width: Width of processing image
        processing_height: Height of processing image
        class_name: Optional class name to apply category-specific processing
    """
    # Categories that need minimal processing (flat/rectangular objects prone to bulging)
    flat_object_categories = ["art-canvas", "carpet"]
    is_flat_object = class_name is not None and class_name in flat_object_categories
    
    # Choose appropriate refinement based on category
    if is_flat_object:
        mask_refined = refine_mask_flat_objects(mask, processing_width, processing_height)
    else:
        mask_refined = refine_mask_universal(mask, processing_width, processing_height)
    
    # Find contours
    contours, _ = cv2.findContours(mask_refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if len(contours) == 0:
        return []
    
    # Process all significant contours (not just the largest)
    # This helps capture disconnected parts
    min_area = 100  # Minimum area threshold
    processed_contours = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            if is_flat_object:
                # For flat objects: use simpler approximation to preserve shape
                perimeter = cv2.arcLength(contour, True)
                epsilon = 0.002 * perimeter  # Slightly larger epsilon for cleaner edges
                simplified = cv2.approxPolyDP(contour, epsilon, True)
            else:
                # For other objects: use advanced smoothing
                smoothed = smooth_contour_advanced(contour)
                
                # Very small epsilon for minimal simplification
                perimeter = cv2.arcLength(smoothed, True)
                epsilon = 0.001 * perimeter  # Very small epsilon
                
                simplified = cv2.approxPolyDP(smoothed, epsilon, True)
                
                # Ensure enough points for high quality
                if len(simplified) < 40:  # Increased from 30 to 40 for better quality
                    # Resample to get more points
                    from scipy.interpolate import splprep, splev
                    
                    points = simplified.reshape(-1, 2).T
                    # Add first point at end for closed curve
                    points = np.column_stack([points, points[:, 0]])
                    
                    try:
                        # Fit spline
                        tck, u = splprep(points, s=0, per=True)
                        # Evaluate at more points - increased for higher quality
                        u_new = np.linspace(0, 1, 60)  # Increased from 40 to 60
                        smooth_points = splev(u_new, tck)
                        simplified = np.array(smooth_points).T.astype(np.int32).reshape(-1, 1, 2)
                    except:
                        pass
            
            processed_contours.append(simplified)
    
    # If multiple contours, return the largest one
    if processed_contours:
        largest_contour = max(processed_contours, key=cv2.contourArea)
        polygon = largest_contour.reshape(-1, 2).tolist()
        
        # CRITICAL: Clamp coordinates to processing image boundaries
        polygon_clamped = clamp_coordinates_to_image(polygon, processing_width, processing_height)
        
        return polygon_clamped
    
    return []

def sort_detected_objects_by_area(detected_objects):
    """Sort detected objects by area in descending order (largest first)"""
    return sorted(detected_objects, key=lambda obj: obj.get('area', 0), reverse=True)

def process_image_with_masks(image, confidence_threshold=0.25):
    """Process a single image with enhanced mask completeness and boundary safety"""
    start_time = time.time()
    
    # Load original image
    original_width, original_height = image.size
    
    # Resize for processing at 1024px (normalized processing)
    processing_image, processing_scale = resize_image_for_processing(image, PROCESSING_HEIGHT)
    processing_width, processing_height = processing_image.size
    
    # Convert to numpy
    image_np = np.array(processing_image)
    
    print(f"   📐 Processing: {original_width}x{original_height} -> {processing_width}x{processing_height}")
    
    # Run RF-DETR detection on processing resolution
    if torch.cuda.is_available():
        with torch.amp.autocast('cuda', dtype=torch.float16):
            with torch.no_grad():
                detections = rf_detr_model.predict(processing_image, threshold=confidence_threshold)
    else:
        with torch.no_grad():
            detections = rf_detr_model.predict(processing_image, threshold=confidence_threshold)
    
    # Extract detection information
    detected_objects = []
    
    try:
        # Extract bounding boxes for SAM with proper numpy conversion
        if hasattr(detections, 'boxes') and hasattr(detections.boxes, 'xyxy'):
            bboxes = detections.boxes.xyxy.cpu().numpy() if detections.boxes.xyxy.is_cuda else detections.boxes.xyxy.numpy()
            if isinstance(bboxes, list):
                bboxes = np.array(bboxes) if bboxes else np.array([]).reshape(0, 4)
            elif len(bboxes.shape) == 1 and len(bboxes) > 0:
                bboxes = bboxes.reshape(1, -1)
        elif hasattr(detections, 'xyxy'):
            bboxes = ensure_numpy_array(detections.xyxy)
        elif hasattr(detections, 'bboxes'):
            bboxes = ensure_numpy_array(detections.bboxes)
        else:
            bboxes = np.array([])
        
        # Extract class IDs and confidences
        if hasattr(detections, 'class_id'):
            class_ids = ensure_numpy_array(detections.class_id)
        elif hasattr(detections, 'cls'):
            class_ids = ensure_numpy_array(detections.cls)
        else:
            class_ids = np.array([])
        
        if hasattr(detections, 'confidence'):
            confidences = ensure_numpy_array(detections.confidence)
        elif hasattr(detections, 'conf'):
            confidences = ensure_numpy_array(detections.conf)
        else:
            confidences = np.array([])
        
        # Process each detection
        if len(bboxes) > 0:
            for i, bbox in enumerate(bboxes):
                if i < len(class_ids) and i < len(confidences):
                    # Try multi-level mask generation with improved parameters
                    mask = get_multi_level_masks_improved(
                        sam_model, image_np, bbox, processing_width, processing_height
                    )
                    
                    # If multi-level failed, try standard approach with retina_masks
                    if mask is None:
                        sam_params = {
                            'imgsz': 1024,  # Use higher resolution for better masks
                            'retina_masks': True,  # CRITICAL: High-quality masks
                            'conf': 0.15,  # Lower confidence for better coverage
                            'iou': 0.3,
                            'max_det': 300,
                            'augment': True,
                        }
                        
                        if torch.cuda.is_available():
                            with torch.amp.autocast('cuda', dtype=torch.float16):
                                with torch.no_grad():
                                    sam_results = sam_model.predict(
                                        source=image_np,
                                        bboxes=bbox.reshape(1, -1),
                                        save=False,
                                        device='cuda:0',
                                        verbose=False,
                                        half=True,
                                        **sam_params
                                    )
                        else:
                            with torch.no_grad():
                                sam_results = sam_model.predict(
                                    source=image_np,
                                    bboxes=bbox.reshape(1, -1),
                                    save=False,
                                    device='cpu',
                                    verbose=False,
                                    half=False,
                                    **sam_params
                                )
                        
                        if sam_results and len(sam_results) > 0:
                            result = sam_results[0]
                            if hasattr(result, 'masks') and result.masks is not None:
                                mask_data = result.masks.data.cpu().numpy()[0]
                                h, w = image_np.shape[:2]
                                
                                # High-quality resize
                                if mask_data.shape != (h, w):
                                    mask = cv2.resize(mask_data.astype(np.float32), (w, h), 
                                                    interpolation=cv2.INTER_CUBIC)
                                    mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
                                    mask = (mask > 0.5).astype(np.uint8) * 255
                                else:
                                    mask = (mask_data > 0.5).astype(np.uint8) * 255
                    
                    if mask is not None:
                        # Calculate mask properties
                        mask_indices = np.where(mask > 0)
                        if len(mask_indices[0]) > 0:
                            # Calculate area from mask
                            area = np.sum(mask > 0)
                            
                            # Calculate center from mask
                            center_y = float(np.mean(mask_indices[0]))
                            center_x = float(np.mean(mask_indices[1]))
                            
                            # Get bounding box from mask
                            y_min, y_max = np.min(mask_indices[0]), np.max(mask_indices[0])
                            x_min, x_max = np.min(mask_indices[1]), np.max(mask_indices[1])
                            
                            # Get class name early to pass to polygon conversion
                            class_id = int(class_ids[i])
                            class_name = CLASS_NAMES_DICT.get(class_id, f"Unknown_{class_id}")
                            
                            # Convert mask to polygon with complete processing and boundary safety
                            # Pass class_name for category-specific processing (art-canvas, carpet use minimal smoothing)
                            polygon = mask_to_polygon_complete(mask, processing_width, processing_height, class_name=class_name)
                            
                            if polygon:
                                # Scale polygon coordinates back to original resolution
                                scaled_polygon = scale_coordinates_to_original(polygon, processing_scale)
                                
                                # Clamp to original image boundaries
                                clamped_polygon = clamp_coordinates_to_image(scaled_polygon, original_width, original_height)
                                
                                # Scale bounding box coordinates back to original
                                original_bbox = [x_min, y_min, x_max, y_max]
                                scaled_bbox = scale_bbox_to_original(original_bbox, processing_scale)
                                
                                # Scale center coordinates back to original
                                scaled_center_x = center_x / processing_scale
                                scaled_center_y = center_y / processing_scale
                                
                                # Scale area back to original
                                scaled_area = int(area / (processing_scale ** 2))
                                
                                # Clamp bounding box to original image boundaries
                                clamped_bbox = [
                                    max(0, min(scaled_bbox[0], original_width - 1)),
                                    max(0, min(scaled_bbox[1], original_height - 1)),
                                    max(0, min(scaled_bbox[2], original_width - 1)),
                                    max(0, min(scaled_bbox[3], original_height - 1))
                                ]
                                
                                # Clamp center coordinates to original image boundaries
                                clamped_center_x = max(0, min(scaled_center_x, original_width - 1))
                                clamped_center_y = max(0, min(scaled_center_y, original_height - 1))
                                
                                detected_objects.append({
                                    "label": class_name,
                                    "confidence": float(confidences[i]),
                                    "mask_polygon": clamped_polygon,  # Scaled back to original, boundary-safe
                                    "polygon_points": len(clamped_polygon),
                                    "bbox_from_mask": [float(x) for x in clamped_bbox],
                                    "area": scaled_area,
                                    "center": [clamped_center_x, clamped_center_y],
                                })
        
    except Exception as e:
        print(f"❌ Error processing detections: {e}")
        import traceback
        traceback.print_exc()
    
    processing_time = time.time() - start_time

    # Sort detected objects by area (largest first)
    sorted_objects = sort_detected_objects_by_area(detected_objects)
    
    # Create result dictionary
    result = {
        "detected_objects": sorted_objects,
        "processing_time": round(processing_time, 3),
        "frame_size": [original_width, original_height],  # Original dimensions
        "original_dimensions": [original_width, original_height],
        "processing_dimensions": [processing_width, processing_height],
        "timestamp": datetime.now().isoformat(),
    }
    
    return result

def handler(job):
    """RunPod handler function"""
    try:
        job_input = job["input"]
        
        # INPUT: job["input"]["image"] - base64 encoded image from POST payload
        if "image" not in job_input:
            return {"error": "No image provided in input"}
        
        image_data = job_input["image"]  # From POST payload
        
        # Decode base64 image (this is the decode_base64_image functionality)
        if image_data.startswith("data:image"):
            # Remove data:image/jpeg;base64, prefix
            image_data = image_data.split(",")[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")  # Single image
        
        # Get confidence threshold (default 0.25)
        confidence_threshold = job_input.get("confidence_threshold", 0.25)
        
        # Process ONE image only (this is process_image_with_masks)
        result = process_image_with_masks(image, confidence_threshold)
        
        # Return JSON immediately (no file saving)
        return {"status": "success", "result": result}
        
    except Exception as e:
        return {"error": str(e)}

# Initialize models when the script starts
if __name__ == "__main__":
    initialize_models()
    
    # Start RunPod serverless handler
    runpod.serverless.start({"handler": handler})