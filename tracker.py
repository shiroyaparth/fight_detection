# tracker.py
from deep_sort_realtime.deepsort_tracker import DeepSort

class PersonTracker:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)  # Remember a person for 30 frames after disappearing
        
        # Store history: {person_id: [(center_x, center_y), ...last 10 positions]}
        self.position_history = {}
    
    def update(self, detections, frame):
        """
        Takes detections from PersonDetector
        Returns tracked objects with consistent IDs
        """
        # DeepSORT expects format: [[x1,y1,w,h], confidence, class]
        ds_input = []
        for det in detections:
            x1, y1, x2, y2, conf = det
            w = x2 - x1
            h = y2 - y1
            ds_input.append(([x1, y1, w, h], conf, 0))
        
        tracks = self.tracker.update_tracks(ds_input, frame=frame)
        
        active_tracks = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            
            # Calculate center point of this person
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            # Store position history (keep last 10 frames)
            if track_id not in self.position_history:
                self.position_history[track_id] = []
            self.position_history[track_id].append((cx, cy))
            if len(self.position_history[track_id]) > 10:
                self.position_history[track_id].pop(0)
            
            active_tracks.append({
                "id": track_id,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy),
                "history": self.position_history[track_id]
            })
        
        return active_tracks