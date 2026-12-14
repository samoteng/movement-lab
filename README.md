# Movement Lab

Movement Lab counts squat repetitions from a webcam or video file. It tracks the hip, knee, and ankle with MediaPipe and shows the selected leg, smoothed knee angle, and rep count over the video.

## Run locally

Clone or download this repository and run the following from its root. The project was developed on macOS with Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the **Pose Landmarker (full)** model from the [MediaPipe model documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models) and save it as `models/pose_landmarker_full.task` inside the repository. Create the `models` directory if needed. The model and local video files are excluded from version control.

```bash
# Use the default webcam
python src/main.py

# Process a local video file
python src/main.py --video /path/to/squats.mov

# Process a video and print the count without opening a window
python src/main.py --video /path/to/squats.mov --no-display
```

With the video window focused, press **r** to reset or **q** to quit. Run `python src/main.py --help` for options such as `--camera`, `--angle 2d`, and custom thresholds.

## How it counts a squat

1. OpenCV reads frames and passes them to MediaPipe Pose Landmarker with increasing timestamps.
2. The app scores each leg by the least visible of its hip, knee, and ankle landmarks. It uses the leg with the higher score if that score is at least 0.5.
3. The hip and ankle define two vectors from the knee. Their included angle is calculated from estimated 3D world landmarks by default, or from 2D pixel coordinates with `--angle 2d`.
4. An exponential moving average smooths the angle. With the default CLI thresholds, the counter enters `DOWN` below 100° and counts a rep when it subsequently rises above 150°. The gap between thresholds helps prevent jitter from repeatedly flipping the state.

The counter holds its state through missing observations. This can preserve a rep through brief occlusion, but a long tracking gap can also connect two separate movements. The 2D angle depends on camera viewpoint.

## Code and tests

| File | Role |
| --- | --- |
| [src/main.py](src/main.py) | Video capture, inference, landmark selection, and application loop |
| [src/geometry.py](src/geometry.py) | Joint-angle calculation in 2D and 3D |
| [src/squat_counter.py](src/squat_counter.py) | Angle smoothing and rep-counting state |
| [src/ui.py](src/ui.py) | Skeleton overlay and on-screen feedback |

```bash
python -m unittest discover tests -v
```

Unit tests cover the geometry and counting logic, including the exact down-threshold boundary, missing observations, and smoothing of an outlier.
