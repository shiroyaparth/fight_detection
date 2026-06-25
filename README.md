# 🥊 Fight Detection System

> **Real-time violent behavior detection in video using YOLOv8, DeepSORT, and MediaPipe Pose**

---

## 📌 Overview

This project is a **computer vision pipeline** that automatically detects violent or aggressive human behavior in video footage (pre-recorded or live webcam). It uses three complementary signals — movement velocity, bounding-box overlap, and pose analysis — to flag suspicious activity with minimal false alarms.

**Evaluated on 50 test clips → 88% accuracy | 80% detection rate | 4% false positive rate**

---

## 🗂️ Project Structure

```
fight_detection/
│
├── main.py              # Entry point — runs the full detection pipeline
├── detector.py          # YOLOv8 person detection
├── tracker.py           # DeepSORT multi-person tracking
├── pose_analyzer.py     # Velocity, overlap & pose rule engine
├── visualizer.py        # Bounding boxes, skeleton overlay, alert banner
├── evaluate.py          # Batch evaluation on labelled test clips
├── config.py            # All tunable thresholds in one place
├── requirements.txt     # Python dependencies
├── yolov8n.pt           # YOLOv8 nano weights (pre-trained on COCO)
└── pose_landmarker_lite.task  # MediaPipe pose model (download separately)
```

---

## ⚙️ How It Works

The system runs each video frame through a three-stage pipeline:

```
Video Frame
    │
    ▼
[1] PersonDetector (YOLOv8)
    └── Detects all people, returns bounding boxes + confidence scores
    │
    ▼
[2] PersonTracker (DeepSORT)
    └── Assigns consistent IDs across frames, maintains position history
    │
    ▼
[3] PoseAnalyzer — 3 rules evaluated per person:
    ├── Rule 1 — Velocity:  Is the person moving faster than threshold?
    ├── Rule 2 — Overlap:   Are two bounding boxes significantly overlapping?
    └── Rule 3 — Pose:      Are arms raised above shoulder level? (MediaPipe)
    │
    ▼
[4] Temporal Smoothing
    └── Alert only fires if rules hold for N consecutive frames (avoids jitter)
    │
    ▼
[5] Visualizer
    └── Draws boxes, skeleton, and "VIOLENT BEHAVIOR DETECTED" banner
```

**Alert logic:** `is_violent = velocity_flag AND (overlap_flag OR pose_flag)`

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourname/fight_detection.git
cd fight_detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install ultralytics deep-sort-realtime mediapipe
```

### 4. Download the MediaPipe pose model

Download **`pose_landmarker_lite.task`** from the [MediaPipe Models page](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) and place it in the project root.

> The YOLOv8 nano weights (`yolov8n.pt`) are included and load automatically.

---

## ▶️ Running the Project

### On a video file

1. Open `main.py` and set the `VIDEO_PATH` variable to your video:

```python
VIDEO_PATH = r"C:\path\to\your\video.mp4"
```

2. Run:

```bash
python main.py
```

3. A window titled **"Fight Detection"** will open. Press **`Q`** to quit.

### On a webcam (live)

In `main.py`, comment out the `VIDEO_PATH` line and uncomment the webcam line:

```python
# VIDEO_PATH = r"..."
cap = cv2.VideoCapture(0)   # 0 = default webcam
```

### Output files generated

| File | Description |
|------|-------------|
| `output_annotated.mp4` | Full video with detection overlays |
| `alert_clips/alert_N.mp4` | Short clips around each alert event |
| `detection_log.txt` | Timestamped log of every alert |

---

## 🎛️ Configuration (`config.py`)

All detection thresholds are in one file — tune these without touching pipeline code:

| Parameter                | Default |               Description                    |
|--------------------------|---------|----------------------------------------------|
| `CONFIDENCE_THRESHOLD`   | `0.5` | Minimum YOLO confidence to count a detection   |
| `IOU_THRESHOLD`          | `0.3` | YOLO non-max-suppression overlap               |
| `VELOCITY_THRESHOLD`     | `15`  | Pixels/frame above which motion is flagged     |
| `OVERLAP_THRESHOLD`      | `0.2` | Min bounding-box IoU to count as "contact"     |
| `ACCELERATION_THRESHOLD` | `15`  | Change in velocity between frames              |
| `ALERT_FRAMES`           | `5`   | Consecutive flagged frames before alert fires  |

**Tip:** Lower `VELOCITY_THRESHOLD` → catches slower fights but more false positives. Raise it for crowded scenes.

---

## 📊 Evaluation

To batch-evaluate against labelled test clips:

1. Edit `evaluate.py` — set `TEST_DIR` and populate `VIOLENCE_CLIPS` / `NONVIOLENCE_CLIPS` with your filenames.

2. Run:

```bash
python evaluate.py
```

Results are printed to the console and saved to `evaluation_results.txt`.

### Results on 50-clip test set
 
| Metric                       | Score                |
|------------------------------|----------------------|
| Overall Accuracy             |**88.0%**             |
| Detection Rate (Sensitivity) | **80.0%**            |
| False Positive Rate          | **4.0%**             |
| True Positives               | 20 / 25              |
| True Negatives               | 24 / 25              |

> Evaluation uses a faster `analyze_person_fast()` method that skips MediaPipe pose for speed — only velocity + overlap rules are applied.

---

## 🧩 Module Reference

### `detector.py` — `PersonDetector`
- Loads YOLOv8 nano model
- Filters detections to class 0 (person) only
- Returns `[x1, y1, x2, y2, confidence]` per person

### `tracker.py` — `PersonTracker`
- Wraps DeepSORT for multi-person tracking
- Maintains rolling position history (last 10 frames) per tracked ID
- Returns list of `{id, bbox, center, history}` dicts

### `pose_analyzer.py` — `PoseAnalyzer`
- **Rule 1 – Velocity:** Rolling average of centroid displacement over last 5 frames
- **Rule 2 – Overlap:** IoU between bounding boxes of all person pairs
- **Rule 3 – Pose:** MediaPipe wrist-vs-shoulder landmark comparison (arms raised)
- `analyze_person()` — full (all 3 rules, used in `main.py`)
- `analyze_person_fast()` — velocity + overlap only (used in `evaluate.py`)

### `visualizer.py`
- Green box = normal person
- Red box + `!! ALERT #ID` = violent person
- Yellow skeleton overlay drawn using MediaPipe landmarks
- Full-width red banner when any alert is active

### `config.py`
- Single source of truth for all numeric thresholds

---

## 📋 Requirements

- Python 3.8+
- OpenCV
- Ultralytics YOLOv8
- MediaPipe (Tasks API, ≥ 0.10)
- DeepSORT Realtime

See `requirements.txt` for the full pinned dependency list.

---

## 📁 Test Video Format

Supported: `.mp4`, `.avi`, and any format OpenCV can read.

For evaluation, organize clips as:
```
test_videos/
├── V_1.mp4      # Violence clips prefixed V_
├── V_2.mp4
├── NV_1.avi     # Non-violence clips prefixed NV_
└── NV_2.mp4
```

---

## 🔮 Possible Improvements

- Add audio analysis (shouting, impact sounds) as a 4th signal
- Train a lightweight classifier on pose sequences instead of rule-based logic
- Add a web dashboard for live monitoring
- Export alert metadata as JSON for downstream logging systems

---

## 👨‍💻 Author

Developed as an academic project in real-time computer vision and human behavior analysis.
