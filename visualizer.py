# visualizer.py
import cv2

def draw_skeleton(frame, landmarks, bbox):
    if not landmarks:
        return

    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1

    connections = [
        (11, 12),           # shoulders
        (11, 13), (13, 15), # left arm
        (12, 14), (14, 16), # right arm
        (11, 23), (12, 24), # torso sides
        (23, 24),           # hips
        (23, 25), (25, 27), # left leg
        (24, 26), (26, 28), # right leg
    ]

    for start_idx, end_idx in connections:
        p1 = landmarks[start_idx]
        p2 = landmarks[end_idx]
        if p1.visibility < 0.4 or p2.visibility < 0.4:
            continue
        px1 = int(x1 + p1.x * bw)
        py1 = int(y1 + p1.y * bh)
        px2 = int(x1 + p2.x * bw)
        py2 = int(y1 + p2.y * bh)
        cv2.line(frame, (px1, py1), (px2, py2), (0, 255, 255), 2)

    for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        lm = landmarks[idx]
        if lm.visibility < 0.4:
            continue
        px = int(x1 + lm.x * bw)
        py = int(y1 + lm.y * bh)
        cv2.circle(frame, (px, py), 4, (0, 255, 255), -1)


def draw_tracks(frame, tracks, violence_flags):
    alert_active = False

    for person in tracks:
        pid = person["id"]
        x1, y1, x2, y2 = person["bbox"]

        flag_data  = violence_flags.get(pid, (False, {}, {}, None))
        is_violent = flag_data[0]
        landmarks  = flag_data[3] if len(flag_data) > 3 else None

        if is_violent:
            color = (0, 0, 255)
            label = f"!! ALERT #{pid}"
            alert_active = True
        else:
            color = (0, 255, 0)
            label = f"Person #{pid}"

        # Skeleton drawn first (behind box)
        draw_skeleton(frame, landmarks, (x1, y1, x2, y2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if alert_active:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 200), -1)
        cv2.putText(frame, "VIOLENT BEHAVIOR DETECTED", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.putText(frame, f"Tracking: {len(tracks)} people", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame