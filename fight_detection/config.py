# config.py

# Detection thresholds
CONFIDENCE_THRESHOLD = 0.5      # YOLO confidence (0-1). Lower = more detections but more false positives
IOU_THRESHOLD = 0.3             # Overlap threshold for YOLO

# Violence detection rules (you'll tune these on Day 2)
VELOCITY_THRESHOLD = 15         # Pixels/frame. Above this = fast/aggressive movement
OVERLAP_THRESHOLD = 0.2         # 0-1. How much two bounding boxes overlap = "contact"
ACCELERATION_THRESHOLD = 15     # Change in velocity between frames
ALERT_FRAMES = 5                # How many consecutive flagged frames before showing ALERT

# Display
BOX_COLOR_NORMAL = (0, 255, 0)   # Green in BGR
BOX_COLOR_ALERT  = (0, 0, 255)   # Red in BGR
FONT = 0                         # cv2.FONT_HERSHEY_SIMPLEX