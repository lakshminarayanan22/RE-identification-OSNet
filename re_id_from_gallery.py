import os
import cv2
import numpy as np
import torch
import torchreid
from torchvision import transforms
from PIL import Image
from yolo_detection import YOLODetector
from person_tracker import DeepSORTTracker

# --- ReID Model with Gallery Matching ---
class ReIDModel:
    def __init__(self, model_name='osnet_x1_0', confidence_threshold=0.7):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Load pre-trained OSNet
        self.model = torchreid.models.build_model(
            num_classes=1000,
            name=model_name,
            pretrained=True
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Gallery embedding storage
        self.gallery_embedding = None
        self.gallery_label = None

    def set_gallery_person(self, frame, bbox, label="Lakshmi"):
        """Set the gallery person embedding from a known image/crop"""
        x1, y1, x2, y2 = map(int, bbox[:4])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError("Invalid gallery crop")
        
        embedding = self.extract_features(frame, [bbox])[0]
        self.gallery_embedding = embedding
        self.gallery_label = label
        print(f"✅ Gallery person set: {label}")

    def extract_features(self, frame, bboxes):
        """Extract ReID features for person crops"""
        features = []
        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox[:4])
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                features.append(np.zeros(512, dtype=np.float32))
                continue

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                embedding = self.model(input_tensor)
                embedding = torch.nn.functional.normalize(embedding, dim=1)
                embedding = embedding.cpu().numpy().flatten()
            features.append(embedding.astype(np.float32))
        return features

    def identify_person(self, new_embedding):
        """Compare new embedding to gallery embedding"""
        if self.gallery_embedding is None:
            return "unknown", 0.0  # No gallery person set

        similarity = np.dot(new_embedding, self.gallery_embedding)  # Cosine similarity
        
        if similarity >= self.confidence_threshold:
            return self.gallery_label, float(similarity)
        else:
            return "unknown", float(similarity)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Paths
    video_path = "/Users/lnarayanansk/Documents/Doodil2r/WhatsApp Video 2025-11-26 at 16.43.23.mp4"
    output_path = "yolo_deepsort_reid_output.mp4"

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Initialize models
    detector = YOLODetector(model_path='yolov8n.pt', confidence_threshold=0.5)
    tracker = DeepSORTTracker(max_age=30, n_init=3, nn_budget=100)
    reid_model = ReIDModel(confidence_threshold=0.7)  # NEW: Set threshold to 0.7

    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Set gallery person (Lakshmi) from first frame or known crop
    gallery_set = False
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 1. YOLO Detection
            detections = detector.detect_persons(frame)

            # 2. Set gallery person from first detection (or first frame with Lakshmi)
            if not gallery_set and len(detections) > 0:
                # Use first detection as gallery person (assumes Lakshmi is present)
                first_bbox = detections[0]
                reid_model.set_gallery_person(frame, first_bbox, label="Lakshmi")
                gallery_set = True
                print("✅ Gallery person (Lakshmi) set from first frame")

            # 3. Extract ReID features for all detections
            bboxes_for_reid = [det[:4] for det in detections]
            reid_features = reid_model.extract_features(frame, bboxes_for_reid)

            # 4. DeepSORT Tracking
            tracked_objects = tracker.update(detections, frame)

            # 5. Identify each tracked person using ReID
            identified_objects = []
            for i, obj in enumerate(tracked_objects):
                x1, y1, x2, y2, track_id, conf = obj
                
                # Get corresponding ReID feature
                if i < len(reid_features):
                    embedding = reid_features[i]
                    identity, similarity = reid_model.identify_person(embedding)
                else:
                    identity, similarity = "unknown", 0.0

                # Store with identity instead of track_id
                identified_objects.append([x1, y1, x2, y2, identity, conf, similarity])

            # 6. Draw results with identity labels
            vis_frame = frame.copy()
            for obj in identified_objects:
                x1, y1, x2, y2, identity, conf, similarity = obj
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Color based on identity
                color = (0, 255, 0) if identity == "Lakshmi" else (0, 0, 255)  # Green=Known, Red=Unknown
                
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                
                # Label with identity and similarity
                label_text = f'{identity} ({similarity:.2f})'
                cv2.putText(vis_frame, label_text, (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Write and display
            out.write(vis_frame)
            cv2.imshow("YOLO + DeepSORT + ReID", vis_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_idx += 1

    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    print(f"✅ Processed {frame_idx} frames. Output saved to: {output_path}")