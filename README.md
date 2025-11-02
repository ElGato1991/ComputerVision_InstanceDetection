# Minimal YOLOv8 Instance Segmentation Demo

This repository contains a minimal script to run YOLOv8 instance segmentation using the `ultralytics` package.

Quick start (Windows PowerShell):

```powershell
# Install requirements
python -m pip install -r requirements.txt

# Run with default webcam (index 0) and show virtual cam FPS
python instanceDetection.py --device 0 --print-fps
```

Install requirements:

```powershell
python -m pip install -r requirements.txt
```

Notes:
- `yolov8n-seg` will be downloaded automatically by `ultralytics` the first time you run the script.
- For a lightweight model on CPU use `yolov8n-seg`; for better accuracy use larger models (v5, v6 models) if available.

## Virtual Camera live view

This repo includes `instanceDetection.py`, which streams the YOLOv8 instance segmentation overlay directly into a virtual camera using `pyvirtualcam`. This lets you select it in apps like Zoom, Teams, OBS, etc.

Usage (Windows PowerShell):

```powershell
# Select camera by index (0, 1, 2, ...)
python instanceDetection.py --device 0

# Flip the input before inference
# h = horizontal mirror, v = vertical, hv = both; default is 'none'
python instanceDetection.py --device 0 --flip h

# Force a specific FPS for the virtual camera (otherwise uses capture FPS)
python instanceDetection.py --device 1 --fps 30

# Adjust model, confidence, and image size
python instanceDetection.py --model yolov8n-seg.pt --conf 0.25 --imgsz 640
```

### Detect only surfaces

You can limit detections to typical “surface” classes from COCO (dining table, couch, bed, bench), or provide your own list by name or class ID:

```powershell
# Use built-in surface filter (dining table, couch, bed, bench)
python instanceDetection.py --device 0 --surfaces-only

# Provide custom classes by name and/or ID (comma-separated)
# Example: keep only dining table (name) and class id 59 (bed)
python instanceDetection.py --device 0 --surface-classes "dining table,59"
```

Notes:
- Class names/IDs are from the model’s label set (COCO for `yolov8n-seg.pt`).
- If a provided class name isn’t recognized, it will be ignored with a warning.

Hotkeys (focus the terminal):
- m: toggle masks
- b: toggle boxes
- l: toggle labels
- c: toggle confidence values
- f: cycle flip mode (none → h → v → hv)
- q: quit

If a local `yolov8n-seg.pt` file is present in the repo folder, it's used automatically; otherwise, Ultralytics will download the model by name. If PyTorch isn't installed, follow the platform-specific instructions at https://pytorch.org/get-started/locally/.
