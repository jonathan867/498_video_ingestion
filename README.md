# Video Ingestion Module

ECE 498 capstone MVP for turning a prerecorded dance video into wrist-motion data that can be compared against live IMU wristband data.

The project is inspired by Just Dance, but instead of scoring from a phone camera during gameplay, this subsystem processes a reference dance video ahead of time. It tracks the dancer's left and right wrists, smooths the resulting trajectories, estimates velocity and acceleration, and writes the result to JSON.

For now, the `motion_signal` section of the JSON is the tentative scorecard. The final high/medium/low movement buckets and scoring schema are still team design decisions.

## Current Pipeline

```text
input video
  -> decode every frame with OpenCV
  -> run MediaPipe Pose on every frame
  -> extract left/right wrist normalized coordinates
  -> build raw MotionTrajectory
  -> smooth wrist trajectories
  -> estimate velocity and acceleration
  -> build MotionSignal
  -> optionally sample MotionSignal into JSON at a chosen interval
```

The pipeline intentionally uses normalized MediaPipe image coordinates. It does not convert wrist positions into real-world centimeters.

## Project Structure

```text
video_ingestion/
  main.py              CLI entry point
  video_loader.py      video metadata and frame decoding
  pose_estimator.py    MediaPipe Pose wrapper
  trajectory.py        raw wrist trajectory data model
  motion_estimator.py  smoothing, velocity, acceleration, sampling
  scorecard.py         JSON scorecard writing
  debug_visualizer.py  debug image exports
  config.py            shared constants
```

The MediaPipe pose landmarker model is expected at:

```text
models/pose_landmarker_lite.task
```

## Setup

From the project root:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The examples below use the current prototype video:

```text
v15044gf0000cpvmsl7og65g5p6d9ghg.mov
```

## Basic Usage

Generate the default placeholder scorecard JSON:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json
```

This writes video metadata and an empty `frames` list. Use the flags below to include trajectory or motion-signal data.

## Motion Signal as Temporary Scorecard

Include the full per-frame smoothed motion signal:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_with_motion_signal.json --include-motion-signal
```

Include the motion signal sampled every 1 second:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_1s.json --include-motion-signal --motion-signal-interval-seconds 1
```

Include the motion signal sampled every 1.5 seconds:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_1_5s.json --include-motion-signal --motion-signal-interval-seconds 1.5
```

Each `motion_signal` row contains the sampled timestamp plus smoothed position, velocity, and acceleration for both wrists:

```json
{
  "timestamp": 1.5063671875,
  "left_wrist": {
    "x": 0.635433292388916,
    "y": 0.6285620093345642,
    "vx": -0.1407814703488961,
    "vy": 0.006033499217443293,
    "ax": -0.3605436214082354,
    "ay": 0.05086185282085567
  },
  "right_wrist": {
    "x": 0.43979774713516234,
    "y": 0.4566520035266876,
    "vx": 0.0979850244167212,
    "vy": -0.04493910825571279,
    "ax": -0.2093410457664678,
    "ay": -0.1999739967372472
  }
}
```

`None` values in Python are written as `null` in JSON. They are expected near the beginning/end of the video or when MediaPipe cannot see a wrist.

## Raw Trajectory Output

Include the raw per-frame wrist trajectory in the JSON:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_with_trajectory.json --include-trajectory
```

Raw trajectory rows contain only the MediaPipe wrist positions before smoothing:

```json
{
  "timestamp": 0.0,
  "left_wrist": { "x": 0.737, "y": 0.6066 },
  "right_wrist": { "x": 0.2592, "y": 0.5012 }
}
```

## Inspection Commands

Verify that OpenCV can decode every frame:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --inspect-frames
```

Run MediaPipe on every frame and print a compact wrist detection summary:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --inspect-trajectory
```

Build the smoothed motion signal and print acceleration availability:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --inspect-motion-signal
```

You can combine inspection and output flags. For example:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_1s.json --inspect-trajectory --inspect-motion-signal --include-motion-signal --motion-signal-interval-seconds 1
```

## Visual Debug Commands

Export sampled debug frames every 2 seconds with left/right wrist dots:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --export-debug-frames debug_frames
```

Export one debug frame nearest to a specific timestamp:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --export-debug-frame-at 8.30 --debug-frame-output-dir debug_frames
```

Export sampled motion debug frames every 1 second with wrist dots and velocity-direction arrows:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov sample_scorecard.json --export-motion-debug-frames motion_debug_frames
```

The coordinate-only debug frames are useful for checking whether MediaPipe loses a wrist when the dancer moves out of frame. The motion-arrow debug frames are useful for sanity-checking whether the velocity direction matches the visible wrist movement.

## Current JSON Shape

The generated JSON currently has this top-level shape:

```json
{
  "metadata": {
    "source_video": "v15044gf0000cpvmsl7og65g5p6d9ghg.mov",
    "fps": 29.873194512875035,
    "frame_count": 450,
    "duration_seconds": 15.063671875,
    "width": 576,
    "height": 1024,
    "sampling_interval_seconds": 2.0,
    "motion_signal_interval_seconds": 1.5
  },
  "frames": [],
  "raw_motion_trajectory": [],
  "motion_signal": []
}
```

`raw_motion_trajectory` appears only when `--include-trajectory` is used.

`motion_signal` appears only when `--include-motion-signal` is used.

`motion_signal_interval_seconds` appears only when `--motion-signal-interval-seconds` is provided.

## Useful Notes

- The first few motion-signal rows may have `null` velocity or acceleration because the smoothing and finite-difference windows need neighboring frames.
- Wrist positions are normalized image coordinates from MediaPipe, not pixels and not real-world units.
- Velocity direction is currently the best debug signal for "which way is the wrist moving right now."
- Acceleration is still useful, but it represents change in velocity, so it can point somewhere different from visible movement direction.
- The final scorecard schema with direction vectors and low/medium/high intensity buckets is not locked yet.

## Validation

Run a quick syntax check:

```bash
.venv/bin/python -m compileall video_ingestion
```

Generate and inspect a sampled temporary scorecard:

```bash
.venv/bin/python -m video_ingestion.main v15044gf0000cpvmsl7og65g5p6d9ghg.mov scorecard_1_5s.json --include-motion-signal --motion-signal-interval-seconds 1.5
```
