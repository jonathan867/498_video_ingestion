"""Command-line entry point for the video ingestion MVP."""

import argparse
import sys
from pathlib import Path

from video_ingestion.config import DEFAULT_TRAJECTORY_PREVIEW_FRAMES
from video_ingestion.debug_visualizer import (
    export_motion_debug_frames,
    export_trajectory_debug_frame_at_timestamp,
    export_trajectory_debug_frames,
)
from video_ingestion.motion_estimator import MotionSignal, build_motion_signal
from video_ingestion.scorecard import build_placeholder_scorecard, write_scorecard
from video_ingestion.trajectory import MotionTrajectory, build_motion_trajectory
from video_ingestion.video_loader import (
    VideoFrame,
    VideoLoadError,
    iter_video_frames,
    read_video_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a placeholder dance scorecard from a video."
    )
    parser.add_argument("input_video", type=Path, help="Path to the input video file.")
    parser.add_argument("output_json", type=Path, help="Path for the output scorecard.")
    parser.add_argument(
        "--inspect-frames",
        action="store_true",
        help="Read every frame and print frame iteration details.",
    )
    parser.add_argument(
        "--inspect-trajectory",
        action="store_true",
        help="Run MediaPipe on every frame and print raw wrist trajectory details.",
    )
    parser.add_argument(
        "--include-trajectory",
        action="store_true",
        help="Include raw per-frame wrist trajectory rows in the output JSON.",
    )
    parser.add_argument(
        "--inspect-motion-signal",
        action="store_true",
        help="Build the smoothed motion signal and print acceleration details.",
    )
    parser.add_argument(
        "--include-motion-signal",
        action="store_true",
        help="Include smoothed position, velocity, and acceleration rows in the output JSON.",
    )
    parser.add_argument(
        "--motion-signal-interval-seconds",
        type=float,
        help="Sample included motion_signal rows at this interval. Omit for every frame.",
    )
    parser.add_argument(
        "--export-debug-frames",
        type=Path,
        help="Directory for sampled frames with left/right wrist dots drawn on top.",
    )
    parser.add_argument(
        "--export-motion-debug-frames",
        type=Path,
        help="Directory for 1-second sampled frames with wrist velocity arrows.",
    )
    parser.add_argument(
        "--export-debug-frame-at",
        type=float,
        help="Timestamp in seconds for exporting one debug frame with wrist dots.",
    )
    parser.add_argument(
        "--debug-frame-output-dir",
        type=Path,
        default=Path("debug_frames"),
        help="Directory for single timestamp debug frame exports.",
    )
    return parser.parse_args()


def inspect_frames(input_video: Path) -> None:
    """Print a compact summary of full-frame iteration."""

    frame_count = 0
    first_frame: VideoFrame | None = None
    last_frame: VideoFrame | None = None

    for frame in iter_video_frames(input_video):
        if first_frame is None:
            first_frame = frame
        last_frame = frame
        frame_count += 1

    if first_frame is None or last_frame is None:
        print("Frame inspection: no frames decoded")
        return

    print(
        "Frame inspection: "
        f"decoded {frame_count} frames, "
        f"first timestamp {first_frame.timestamp_seconds:.3f}s, "
        f"last timestamp {last_frame.timestamp_seconds:.3f}s, "
        f"frame shape {first_frame.image.shape}"
    )


def print_trajectory_summary(
    trajectory: MotionTrajectory,
    preview_frames: int = DEFAULT_TRAJECTORY_PREVIEW_FRAMES,
) -> None:
    """Print a compact, human-readable trajectory preview."""

    print(
        "Trajectory inspection: "
        f"{trajectory.frame_count} frames processed, "
        f"left wrist detected {trajectory.left_detection_count}/{trajectory.frame_count}, "
        f"right wrist detected {trajectory.right_detection_count}/{trajectory.frame_count}"
    )
    print("Trajectory preview:")

    for index in range(min(preview_frames, trajectory.frame_count)):
        print(
            f"  frame {index}: "
            f"t={trajectory.timestamps[index]:.3f}s, "
            f"left=({format_optional_float(trajectory.left_x[index])}, "
            f"{format_optional_float(trajectory.left_y[index])}), "
            f"right=({format_optional_float(trajectory.right_x[index])}, "
            f"{format_optional_float(trajectory.right_y[index])})"
        )


def print_motion_signal_summary(
    motion_signal: MotionSignal,
    preview_frames: int = DEFAULT_TRAJECTORY_PREVIEW_FRAMES,
) -> None:
    """Print a compact motion signal summary with acceleration preview rows."""

    print(
        "Motion signal inspection: "
        f"{motion_signal.frame_count} frames processed, "
        f"left acceleration available {motion_signal.left_acceleration_count}/{motion_signal.frame_count}, "
        f"right acceleration available {motion_signal.right_acceleration_count}/{motion_signal.frame_count}"
    )
    print("Motion signal preview:")

    printed = 0
    for index in range(motion_signal.frame_count):
        has_left_acceleration = (
            motion_signal.left_ax[index] is not None and motion_signal.left_ay[index] is not None
        )
        has_right_acceleration = (
            motion_signal.right_ax[index] is not None and motion_signal.right_ay[index] is not None
        )
        if not has_left_acceleration and not has_right_acceleration:
            continue

        print(
            f"  frame {index}: "
            f"t={motion_signal.timestamps[index]:.3f}s, "
            f"left_a=({format_optional_float(motion_signal.left_ax[index])}, "
            f"{format_optional_float(motion_signal.left_ay[index])}), "
            f"right_a=({format_optional_float(motion_signal.right_ax[index])}, "
            f"{format_optional_float(motion_signal.right_ay[index])})"
        )
        printed += 1
        if printed >= preview_frames:
            break

    if printed == 0:
        print("  no acceleration values available")


def format_optional_float(value: float | None) -> str:
    if value is None:
        return "None"
    return f"{value:.4f}"


def main() -> int:
    args = parse_args()

    try:
        if (
            args.motion_signal_interval_seconds is not None
            and args.motion_signal_interval_seconds <= 0
        ):
            raise ValueError("Motion signal interval must be greater than zero")

        metadata = read_video_metadata(args.input_video)
        if args.inspect_frames:
            inspect_frames(args.input_video)

        trajectory = None
        needs_trajectory = (
            args.inspect_trajectory
            or args.inspect_motion_signal
            or args.include_motion_signal
            or args.include_trajectory
            or args.export_debug_frames
            or args.export_motion_debug_frames
            or args.export_debug_frame_at is not None
        )
        if needs_trajectory:
            trajectory = build_motion_trajectory(args.input_video)

        if args.inspect_trajectory and trajectory is not None:
            print_trajectory_summary(trajectory)

        motion_signal = None
        if (
            args.inspect_motion_signal
            or args.include_motion_signal
            or args.export_motion_debug_frames
        ) and trajectory is not None:
            motion_signal = build_motion_signal(trajectory)

        if args.inspect_motion_signal and motion_signal is not None:
            print_motion_signal_summary(motion_signal)

        if args.export_debug_frames and trajectory is not None:
            exported_paths = export_trajectory_debug_frames(
                args.input_video,
                trajectory,
                args.export_debug_frames,
            )
            print(
                f"Exported {len(exported_paths)} debug frame images: "
                f"{args.export_debug_frames}"
            )

        if args.export_motion_debug_frames and motion_signal is not None:
            exported_paths = export_motion_debug_frames(
                args.input_video,
                motion_signal,
                args.export_motion_debug_frames,
            )
            print(
                f"Exported {len(exported_paths)} motion debug frame images: "
                f"{args.export_motion_debug_frames}"
            )

        if args.export_debug_frame_at is not None and trajectory is not None:
            output_path = export_trajectory_debug_frame_at_timestamp(
                args.input_video,
                trajectory,
                args.debug_frame_output_dir,
                args.export_debug_frame_at,
            )
            print(f"Exported debug frame image: {output_path}")

        scorecard = build_placeholder_scorecard(
            args.input_video,
            metadata,
            raw_motion_trajectory=trajectory if args.include_trajectory else None,
            motion_signal=motion_signal if args.include_motion_signal else None,
            motion_signal_interval_seconds=args.motion_signal_interval_seconds,
        )
        write_scorecard(scorecard, args.output_json)
    except (FileNotFoundError, OSError, ValueError, VideoLoadError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Wrote placeholder scorecard: {args.output_json}")
    print(
        "Video metadata: "
        f"{metadata.frame_count} frames, "
        f"{metadata.fps:.2f} FPS, "
        f"{metadata.duration_seconds:.2f}s, "
        f"{metadata.width}x{metadata.height}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
