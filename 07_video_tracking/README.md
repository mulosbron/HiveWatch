# Video Tracking (Top-Down Hive Entrance)

Batch and single-video tracking for bees and wasps using Ultralytics ByteTrack (`video_tracker.py`).

## Features

- Loads the YOLO detector once across all videos in a batch and resets tracker state between videos.
- Tracks bees and wasps with fixed-length motion trails (`--trail-len`, default `25`) and evicts stale track IDs every 60 frames so memory stays bounded on long streams.
- Counts bees crossing a virtual entrance line (`IN` / `OUT`) with a +/-6 pixel hysteresis dead zone.
- Triggers a persistent wasp threat alert after `--wasp-alert-frames` consecutive frames contain a wasp (default `3`).
- Supports optional Stage-2 native-resolution bee crop inspection for pollen and varroa via `--pv-model`.
- Writes annotated `tracked_<name>.mp4` videos and a `tracking_summary.json` telemetry report to `--output` (default: `07_video_tracking/results`).

## Usage

```bash
# Track all videos in 07_video_tracking/source_videos
python 07_video_tracking/video_tracker.py --source 07_video_tracking/source_videos --conf 0.45

# Track a single video with custom line position and Stage-2 model
python 07_video_tracking/video_tracker.py --source 07_video_tracking/source_videos/beevswasp.mp4 --line-pos 0.5 --pv-model path/to/pv_best.pt

# Quick smoke check capped at 300 frames per video
python 07_video_tracking/video_tracker.py --source 07_video_tracking/source_videos --max-frames 300
```

## Key Flags

- `--model` - Explicit bee/wasp `.pt` weights (defaults to the first available checkpoint under `03_model_training/runs/detect/`).
- `--pv-model` - Optional Stage-2 pollen/varroa `.pt` weights.
- `--tracker` - Ultralytics tracker config (default: `bytetrack.yaml`).
- `--conf`, `--pv-conf`, `--iou`, `--imgsz` - Detection thresholds and inference size (default `imgsz=640`).
- `--line-pos` - Normalized Y position of the entrance line (default: `0.5`).
- `--trail-len` - Maximum trail points kept per track ID (default: `25`).
- `--wasp-alert-frames` - Consecutive frames with a wasp required to increment the alert count (default: `3`).
- `--max-frames` - Optional frame cap per video (`0` processes the entire video).
