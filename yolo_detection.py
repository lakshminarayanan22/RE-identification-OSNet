import torch
import cv2
from ultralytics import YOLO
import numpy as np

class YOLODetector:
    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.8):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)
        self.model.to(device)
        self.confidence_threshold = confidence_threshold

    def detect_persons(self, frame):
        results = self.model(frame, classes=[0])  # Class 0 is 'person' in COCO
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = box.cls[0].cpu().numpy()

                    if conf >= self.confidence_threshold:
                        detections.append([x1, y1, x2, y2, conf, cls]) #conf is confidence threshold

        return np.array(detections) if len(detections) > 0 else np.array([])

    def draw_detections(self, frame, detections):
        output_frame = frame.copy()

        if len(detections) > 0:
            for detection in detections:
                x1, y1, x2, y2, conf, cls = detection
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(output_frame, f'Person {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return output_frame