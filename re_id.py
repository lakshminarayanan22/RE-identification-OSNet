import os
import cv2
import numpy as np
import torch
import torchreid
from torchvision import transforms
from PIL import Image
import json
import base64


from yolo_detection import YOLODetector
from person_tracker import DeepSORTTracker

def extract_embeddings_from_video(video_path, output_json_path, max_embeddings_per_person=5, confidence_thresh=0.5):
    """
    Extracts 512-dim OSNet embeddings for a person in a video and saves them to a JSON file.

    Args:
        video_path (str): Path to the input video file.
        output_json_path (str): Path to save the JSON file containing embeddings.
        max_embeddings_per_person (int): Max number of embeddings to save per person.
        confidence_thresh (float): Confidence threshold for YOLO detections. Lowering this might capture more (potentially less accurate) detections.
    """
    print("Initializing models...")
    device = torch.device('cpu') # Use CPU for simplicity

    # --- Initialize OSNet ---
    osnet_model = torchreid.models.build_model(
        num_classes=1000,
        name='osnet_x1_0',
        pretrained=True
    )
    osnet_model = osnet_model.to(device)
    osnet_model.eval()

    # Define OSNet transforms
    osnet_transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # --- Initialize YOLO ---
    yolo_detector = YOLODetector(model_path='yolov8n.pt', confidence_threshold=confidence_thresh)

    # --- Open Video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    # --- Storage ---
    embeddings_json = []
    embedding_count = 0
    frame_idx = 0

    print(f"Processing video: {video_path}")
    print(f"Target: Up to {max_embeddings_per_person} embeddings (or until video ends).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. YOLO Detection
        detections = yolo_detector.detect_persons(frame)
        print(f"Frame {frame_idx}: Found {len(detections)} detections") # Debug print

        # Process detections
        for det in detections:
            # --- Handle varying detection format ---
            # Assume format might be [x1, y1, x2, y2, conf, ...] or [x1, y1, x2, y2, conf]
            # Extract the first 5 values: x1, y1, x2, y2, conf
            if len(det) >= 5:
                 x1, y1, x2, y2, conf = det[0], det[1], det[2], det[3], det[4]
            else:
                 print(f"Skipping detection {det} due to unexpected format (length < 5)")
                 continue

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Crop person
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0 and embedding_count < max_embeddings_per_person: # This condition correctly checks the limit
                try:
                    # Convert crop to RGB PIL Image
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(crop_rgb)

                    # Apply OSNet transform
                    input_tensor = osnet_transform(pil_img).unsqueeze(0).to(device)

                    # Extract feature
                    with torch.no_grad():
                        feature = osnet_model(input_tensor)
                        feature = torch.nn.functional.normalize(feature, dim=1) # L2 normalize
                        feature_np = feature.cpu().numpy().flatten().astype(np.float32) # Shape [512]

                    # Encode feature to base64
                    feature_bytes = feature_np.tobytes()
                    feature_b64 = base64.b64encode(feature_bytes).decode('utf-8')

                    # Add to list (assuming identity is known or defaulting to 'person')
                    embeddings_json.append({
                        "identity": "Lakshmi", # Change this if identity is dynamic
                        "image_path": f"frame_{frame_idx}_det_{embedding_count}.jpg", # Placeholder
                        "embedding": feature_b64
                    })
                    embedding_count += 1
                    print(f"Extracted embedding {embedding_count}/{max_embeddings_per_person} (Frame {frame_idx})")

                    # Check again after incrementing, just in case
                    if embedding_count >= max_embeddings_per_person:
                        print(f"Reached max embeddings ({max_embeddings_per_person}). Stopping extraction early.")
                        break # Break inner loop (detections) if limit reached

                except Exception as e:
                    print(f"Error processing crop from frame {frame_idx}: {e}")
                    continue # Skip this crop on error

        # Check again after processing all detections in the frame, to break outer loop (frames) too
        if embedding_count >= max_embeddings_per_person:
             break # Break outer loop (frames) if limit reached

        frame_idx += 1

    cap.release()

    # --- Save JSON ---
    print(f"Saving {len(embeddings_json)} embeddings to {output_json_path}...")
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(embeddings_json, f, indent=2)
    print(f"✅ Embeddings saved to: {output_json_path}")
    print(f"   Actual number of embeddings saved: {len(embeddings_json)}")


# --- Example Usage ---
extract_embeddings_from_video(
    video_path="/Users/lnarayanansk/Documents/Doodil2r/Lakshmi.mov",
    output_json_path="/Users/lnarayanansk/Documents/Doodil2r/video_embeddings.json", # New output file
    max_embeddings_per_person=10, # Set to 10 here
    confidence_thresh=0.5 # Try lowering if you get too few detections
)
