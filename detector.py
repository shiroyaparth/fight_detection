# detector.py
from ultralytics import YOLO

class PersonDetector:
    def __init__(self):
        # This downloads the YOLOv8 nano model (~6MB) automatically on first run
        self.model = YOLO("yolov8n.pt")
    
    def detect(self, frame):
        """
        Takes a video frame (numpy array from OpenCV)
        Returns list of bounding boxes for detected PEOPLE only
        Each box = [x1, y1, x2, y2, confidence]
        """
        results = self.model(frame, verbose=False)[0]
        
        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            
            # Class 0 in COCO dataset = person
            if class_id == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                
                if confidence > 0.5:
                    detections.append([x1, y1, x2, y2, confidence])
        
        return detections