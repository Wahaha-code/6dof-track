# 6dof-track

6DoF tracking for a stylus-like stick using ArUco markers and a calibrated camera.

## Features
- 6DoF pose estimation from multiple ArUco markers.
- Camera calibration support via OpenCV YAML parameters.
- Frame-by-frame pose smoothing with reprojection error checks.
- Live visualization with axes overlays and basic HUD stats.

## Requirements
- Python 3.10+ (tested with 3.11)
- A USB camera accessible via V4L2 (Linux)
- OpenCV with ArUco support (`opencv-contrib-python`)

Install dependencies:
```bash
python -m pip install -r python/requirements.txt
```

## Quick Start
1) Calibrate your camera and place the calibration file at:
   `python/params/camera_params_c922_f30.yml`
2) Update the camera device path in `python/app/marker_tracker.py` if needed.
3) Run the tracker:
```bash
python python/run_marker_tracker.py
```

## Controls
- `q` quit
- `a` toggle hardware autofocus
- `u` focus up
- `d` focus down

## Configuration
Edit these in `python/app/marker_tracker.py`:
- `CAMERA_DEVICE`: V4L2 device path.
- `USE_HARDWARE_AUTOFOCUS`: enable/disable autofocus.
- `FRAME_WIDTH` / `FRAME_HEIGHT` / `FPS`: capture settings.

Marker layout and stylus length are defined in:
- `python/app/dimensions.py`

## Project Layout
```
python/
  app/
    marker_tracker.py
    dimensions.py
  params/
    camera_params_c922_f30.yml
  run_marker_tracker.py
  requirements.txt
```

## Troubleshooting
- If the window opens but no markers are detected, confirm:
  - The camera calibration file contains `camera_matrix` and
    `distortion_coefficients`.
  - Your markers match `DICT_4X4_100` and IDs in `dimensions.py`.
  - The camera device path is correct for your system.

## License
No license specified yet.
