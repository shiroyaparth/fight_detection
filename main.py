import cv2
from collections import deque
from detector import PersonDetector
from tracker import PersonTracker
from pose_analyzer import PoseAnalyzer
from visualizer import draw_tracks

# --- CONFIG ---
#VIDEO_PATH = r"C:\Partition\fight_detection\test_videos\V\demo.mp4"  # comment it, if using webcame
VIDEO_PATH = r"D:\project\fight_detection\fight_detection\test_videos\V\demo.mp4"  # comment it, if using webcame
SAVE_OUTPUT = True
OUTPUT_PATH = "output_annotated.mp4"
CLIPS_FOLDER = "alert_clips"

import os
os.makedirs(CLIPS_FOLDER, exist_ok=True)

# --- SETUP ---
detector = PersonDetector()
tracker  = PersonTracker()
analyzer = PoseAnalyzer()

cap    = cv2.VideoCapture(VIDEO_PATH)
#cap = cv2.VideoCapture(0)   # for webcame
fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if SAVE_OUTPUT:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

# --- BUFFER SETUP ---
BUFFER_SECONDS  = 2                          # seconds of frames to keep before alert
buffer          = deque(maxlen=fps * BUFFER_SECONDS)  # rolling buffer
POST_ALERT_SECS = 3                          # seconds to record AFTER alert
post_alert_countdown  = 0                    # counts down frames remaining to record
clip_writer           = None                 # active clip VideoWriter
clip_count            = 0                    # how many clips saved so far
last_clip_frame       = -fps * 5             # prevent saving clips too close together

frame_num  = 0
alert_log  = []
SMOOTHING_WINDOW = 3                        # frames condition must hold before alert
alert_frame_counts = {}                     # {person_id: consecutive_flagged_frames}

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler("detection_log.txt", mode='w'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger()
log.info("System started — video: %s", VIDEO_PATH)
log.info("Thresholds — smoothing window: %d frames | buffer: %ds | post-alert: %ds",
         SMOOTHING_WINDOW, BUFFER_SECONDS, POST_ALERT_SECS)
print("Processing... Press Q to quit")

cv2.namedWindow("Fight Detection", cv2.WINDOW_NORMAL)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_num += 1

    # --- PIPELINE ---
    detections     = detector.detect(frame)
    tracks         = tracker.update(detections, frame)
    violence_flags = {}

    alert_this_frame = False

    for person in tracks:
        is_violent, reasons, details, landmarks = analyzer.analyze_person(frame, person, tracks)

        pid = person["id"]

        # Temporal smoothing — count consecutive flagged frames per person
        if is_violent:
            alert_frame_counts[pid] = alert_frame_counts.get(pid, 0) + 1
        else:
            alert_frame_counts[pid] = 0  # reset if rules stop firing

        # Only raise alert if condition held for SMOOTHING_WINDOW consecutive frames
        smoothed_alert = alert_frame_counts.get(pid, 0) >= SMOOTHING_WINDOW

        violence_flags[pid] = (smoothed_alert, reasons, details, landmarks)

        if smoothed_alert:
            alert_this_frame = True
            ts = frame_num / fps
            alert_log.append({
                "time_seconds": round(ts, 2),
                "person_id": pid,
                "reasons": reasons
            })
            triggered_rules = [k for k, v in reasons.items() if v]
            log.warning(
                "ALERT | t=%.2fs frame=%d | Person #%s | rules=%s | "
                "vel=%.1fpx iou=%.2f pose=%s | consecutive=%d frames",
                ts, frame_num, str(pid), triggered_rules,
                details.get("velocity", 0), details.get("overlap", 0),
                details.get("pose", False),
                alert_frame_counts.get(pid, 0)
            )

    # --- DRAW ---
    annotated_frame = draw_tracks(frame.copy(), tracks, violence_flags)

    # --- CLIP SAVER ---
    # Start a new clip when alert fires (cooldown: 5 seconds between clips)
    if alert_this_frame and clip_writer is None and (frame_num - last_clip_frame) > fps * 5:
        clip_count += 1
        clip_path  = os.path.join(CLIPS_FOLDER, f"alert_{clip_count}.mp4")
        clip_writer = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))
        post_alert_countdown = fps * POST_ALERT_SECS

        # Write buffered frames first (footage BEFORE alert)
        print(f"  >> Saving alert clip: {clip_path}")
        for buffered_frame in buffer:
            clip_writer.write(buffered_frame)

        last_clip_frame = frame_num

    # Write current frame to active clip
    if clip_writer is not None:
        clip_writer.write(annotated_frame)
        post_alert_countdown -= 1

        # Stop clip after post-alert seconds
        if post_alert_countdown <= 0:
            clip_writer.release()
            clip_writer = None
            print(f"  >> Clip saved.")

    # Always add current frame to rolling buffer
    buffer.append(annotated_frame)

    # --- SHOW ---
    cv2.imshow("Fight Detection", annotated_frame)
    cv2.resizeWindow("Fight Detection", 960, 720)
    if SAVE_OUTPUT:
        out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEANUP ---
if clip_writer:
    clip_writer.release()
cap.release()
if SAVE_OUTPUT:
    out.release()
cv2.destroyAllWindows()

print(f"\n=== DONE ===")
print(f"Alert clips saved: {clip_count} → folder: {CLIPS_FOLDER}/")
print(f"Total alerts logged: {len(alert_log)}")
log.info("=== SESSION SUMMARY ===")
log.info("Total frames processed : %d", frame_num)
log.info("Total alerts logged    : %d", len(alert_log))
log.info("Alert clips saved      : %d -> %s/", clip_count, CLIPS_FOLDER)
if alert_log:
    times = [a["time_seconds"] for a in alert_log]
    log.info("First alert at         : %.2fs", min(times))
    log.info("Last alert at          : %.2fs", max(times))
log.info("Full log saved to      : detection_log.txt")