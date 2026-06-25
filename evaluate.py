# evaluate.py
# Run this separately after main.py is working.
# Usage: python evaluate.py
# Edit the VIOLENCE_CLIPS and NONVIOLENCE_CLIPS lists below to point to your test files.

import cv2
import os
import time
from detector import PersonDetector
from tracker import PersonTracker
from pose_analyzer import PoseAnalyzer

# --- CONFIGURE YOUR TEST CLIPS HERE ---
TEST_DIR = r"C:\Partition\fight_detection\test_videos"

VIOLENCE_CLIPS    = ["V_1.mp4", "V_2.mp4", "V_3.mp4", "V_4.avi", "V_5.mp4", "V_6.avi", "V_7.mp4", "V_8.mp4", "V_9.avi", "V_10.mp4", "V_11.mp4", "V_12.mp4", "V_13.mp4", "V_14.mp4", "V_15.mp4", "V_16.mp4", "V_17.mp4", "V_18.mp4", "V_19.mp4", "V_20.mp4", "V_21.mp4", "V_22.mp4", "V_23.mp4", "V_24.mp4", "V_25.mp4"]
NONVIOLENCE_CLIPS = ["NV_1.avi", "NV_2.mp4", "NV_3.avi", "NV_4.avi", "NV_5.mp4", "NV_6.avi", "NV_7.avi", "NV_8.avi", "NV_9.avi", "NV_10.avi", "NV_11.avi", "NV_12.avi", "NV_13.avi", "NV_14.avi", "NV_15.avi", "NV_16.avi", "NV_17.avi", "NV_18.avi", "NV_19.avi", "NV_20.mp4", "NV_21.mp4", "NV_22.mp4", "NV_23.mp4", "NV_24.mp4", "NV_25.mp4"]

SMOOTHING_WINDOW = 5   # must match main.py

# --- SETUP ---
detector = PersonDetector()
tracker  = PersonTracker()
analyzer = PoseAnalyzer()

def run_clip(filepath):
    """
    Runs the full detection pipeline on one clip.
    Returns: (alert_detected: bool, alert_count: int, fps: float)
    """
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        print(f"  [ERROR] Could not open: {filepath}")
        return False, 0, 0.0

    # Reset tracker state between clips
    from tracker import PersonTracker as PT
    local_tracker = PT()

    alert_frame_counts = {}
    alert_count        = 0
    frame_num          = 0
    start_time         = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1

        detections = detector.detect(frame)
        tracks     = local_tracker.update(detections, frame)

        for person in tracks:
            is_violent, reasons, details, _ = analyzer.analyze_person_fast(frame, person, tracks)
            pid = person["id"]

            if is_violent:
                alert_frame_counts[pid] = alert_frame_counts.get(pid, 0) + 1
            else:
                alert_frame_counts[pid] = 0

            if alert_frame_counts.get(pid, 0) >= SMOOTHING_WINDOW:
                alert_count += 1

    cap.release()
    elapsed   = time.time() - start_time
    clip_fps  = round(frame_num / elapsed, 1) if elapsed > 0 else 0
    detected  = alert_count > 0

    return detected, alert_count, clip_fps


# --- RUN EVALUATION ---
print("\n" + "="*55)
print("  EVALUATION — Violence Detection System")
print("="*55)

results = []

print("\n[VIOLENCE CLIPS] — expected: ALERT")
for fname in VIOLENCE_CLIPS:
    path      = os.path.join(TEST_DIR, fname)
    detected, count, speed = run_clip(path)
    status    = "✓ CORRECT" if detected else "✗ MISSED"
    results.append({"file": fname, "expected": True, "detected": detected})
    print(f"  {status:<12} {fname:<20} alerts={count:>4}  speed={speed} FPS")

print("\n[NON-VIOLENCE CLIPS] — expected: NO ALERT")
for fname in NONVIOLENCE_CLIPS:
    path      = os.path.join(TEST_DIR, fname)
    detected, count, speed = run_clip(path)
    status    = "✓ CORRECT" if not detected else "✗ FALSE POSITIVE"
    results.append({"file": fname, "expected": False, "detected": detected})
    print(f"  {status:<18} {fname:<20} alerts={count:>4}  speed={speed} FPS")

# --- METRICS ---
violence_clips    = [r for r in results if r["expected"] == True]
nonviolence_clips = [r for r in results if r["expected"] == False]

tp = sum(1 for r in violence_clips    if r["detected"] == True)   # correctly flagged
fn = sum(1 for r in violence_clips    if r["detected"] == False)  # missed fights
tn = sum(1 for r in nonviolence_clips if r["detected"] == False)  # correctly clean
fp = sum(1 for r in nonviolence_clips if r["detected"] == True)   # false alarms

detection_rate = round(tp / len(violence_clips)    * 100, 1) if violence_clips    else 0
fp_rate        = round(fp / len(nonviolence_clips) * 100, 1) if nonviolence_clips else 0
accuracy       = round((tp + tn) / len(results)    * 100, 1) if results           else 0

print("\n" + "="*55)
print("  RESULTS SUMMARY")
print("="*55)
print(f"  Total clips tested     : {len(results)}")
print(f"  True Positives  (TP)   : {tp}  — fights correctly detected")
print(f"  False Negatives (FN)   : {fn}  — fights missed")
print(f"  True Negatives  (TN)   : {tn}  — normal clips correctly clean")
print(f"  False Positives (FP)   : {fp}  — normal clips wrongly flagged")
print(f"")
print(f"  Detection Rate         : {detection_rate}%")
print(f"  False Positive Rate    : {fp_rate}%")
print(f"  Overall Accuracy       : {accuracy}%")
print("="*55)

# Save results to txt for report
with open("evaluation_results.txt", "w", encoding="utf-8") as f:
    f.write("EVALUATION RESULTS\n")
    f.write("="*40 + "\n")
    f.write(f"Detection Rate    : {detection_rate}%\n")
    f.write(f"False Pos Rate    : {fp_rate}%\n")
    f.write(f"Overall Accuracy  : {accuracy}%\n")
    f.write(f"TP={tp} FN={fn} TN={tn} FP={fp}\n")
    f.write("\nPer-clip results:\n")
    for r in results:
        tag = "VIOLENCE" if r["expected"] else "NORMAL"
        out = "DETECTED" if r["detected"] else "CLEAN"
        f.write(f"  [{tag}] {r['file']} -> {out}\n")

print(f"\n  Results saved to evaluation_results.txt")