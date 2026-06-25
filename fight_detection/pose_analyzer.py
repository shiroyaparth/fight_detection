# pose_analyzer.py — works with MediaPipe 0.10.32 (new Tasks API)
import math
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from config import VELOCITY_THRESHOLD, OVERLAP_THRESHOLD

class PoseAnalyzer:
    def __init__(self):
        self.prev_velocities = {}

        # New MediaPipe Tasks API
        base_options = mp_python.BaseOptions(
            model_asset_path="pose_landmarker_lite.task"
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            num_poses=4,                    # detect up to 4 people at once
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        print("MediaPipe Pose loaded successfully")

    # ---- RULE 1: VELOCITY ----
    def calculate_velocity(self, history):
        if len(history) < 2:
            return 0
        # Rolling average over all available history (up to 5 frames)
        velocities = []
        for i in range(max(1, len(history) - 5), len(history)):
            p1 = history[i - 1]
            p2 = history[i]
            v = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
            velocities.append(v)
        return sum(velocities) / len(velocities)

    def check_velocity_rule(self, person_id, history):
        velocity = self.calculate_velocity(history)
        return velocity > VELOCITY_THRESHOLD, velocity

    # ---- RULE 2: OVERLAP ----
    def calculate_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        if x2 < x1 or y2 < y1:
            return 0.0
        intersection = (x2-x1) * (y2-y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def check_overlap_rule(self, all_tracks, current_person_id):
        current = next((t for t in all_tracks if t["id"] == current_person_id), None)
        if not current:
            return False, 0
        max_iou = 0
        for other in all_tracks:
            if other["id"] == current_person_id:
                continue
            iou = self.calculate_iou(current["bbox"], other["bbox"])
            max_iou = max(max_iou, iou)
        return max_iou > OVERLAP_THRESHOLD, max_iou

    # ---- RULE 3: POSE (ARM ELEVATION) ----
    def analyze_pose(self, frame, bbox):
        """
        Crops the person, runs MediaPipe pose,
        returns True if wrists are above shoulders (raised arms)
        """
        x1, y1, x2, y2 = bbox
        margin = 15
        x1m = max(0, x1 - margin)
        y1m = max(0, y1 - margin)
        x2m = min(frame.shape[1], x2 + margin)
        y2m = min(frame.shape[0], y2 + margin)

        person_crop = frame[y1m:y2m, x1m:x2m]
        if person_crop.size == 0:
            return False, None

        # New API requires mp.Image format
        rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)

        result = self.landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return False, None

        # Use first detected pose in the crop
        landmarks = result.pose_landmarks[0]

        # Landmark indices (same as before):
        # 11 = left shoulder,  12 = right shoulder
        # 15 = left wrist,     16 = right wrist
        left_shoulder  = landmarks[11]
        right_shoulder = landmarks[12]
        left_wrist     = landmarks[15]
        right_wrist    = landmarks[16]

        # y increases downward, so wrist.y < shoulder.y = wrist is ABOVE shoulder
        left_raised  = left_wrist.y  < left_shoulder.y  and left_wrist.visibility  > 0.5
        right_raised = right_wrist.y < right_shoulder.y and right_wrist.visibility > 0.5

        arms_raised = left_raised or right_raised
        return arms_raised, landmarks

    # ---- COMBINE ALL 3 RULES ----

    def analyze_person(self, frame, person, all_tracks):
        reasons = {}
        details = {}

        # Rule 1
        vel_flag, velocity = self.check_velocity_rule(person["id"], person["history"])
        reasons["velocity"] = vel_flag
        details["velocity"] = round(velocity, 1)

        # Rule 2
        overlap_flag, iou = self.check_overlap_rule(all_tracks, person["id"])
        reasons["overlap"] = overlap_flag
        details["overlap"] = round(iou, 2)

        # Rule 3 — now keeping landmarks
        pose_flag, landmarks = self.analyze_pose(frame, person["bbox"])
        reasons["pose"] = pose_flag
        details["pose"] = pose_flag

        # triggered  = sum(reasons.values())
        # is_violent = triggered >= 2
        is_violent = vel_flag and (overlap_flag or pose_flag)

        return is_violent, reasons, details, landmarks  # ← landmarks added here
    
    def analyze_person_fast(self, frame, person, all_tracks):
        """Evaluation-only version — skips MediaPipe pose for speed."""
        reasons = {}
        details = {}

        vel_flag, velocity = self.check_velocity_rule(person["id"], person["history"])
        reasons["velocity"] = vel_flag
        details["velocity"] = round(velocity, 1)

        overlap_flag, iou = self.check_overlap_rule(all_tracks, person["id"])
        reasons["overlap"] = overlap_flag
        details["overlap"] = round(iou, 2)

        reasons["pose"] = False
        details["pose"] = False

        is_violent = vel_flag and overlap_flag
        return is_violent, reasons, details, None