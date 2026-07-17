"""Scorecard creation and JSON serialization."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from video_ingestion.config import DEFAULT_SAMPLING_INTERVAL_SECONDS
from video_ingestion.motion_estimator import MotionSignal
from video_ingestion.trajectory import MotionTrajectory
from video_ingestion.video_loader import VideoMetadata


def build_placeholder_scorecard(
    source_video: Path,
    metadata: VideoMetadata,
    sampling_interval_seconds: float = DEFAULT_SAMPLING_INTERVAL_SECONDS,
    raw_motion_trajectory: MotionTrajectory | None = None,
    motion_signal: MotionSignal | None = None,
    motion_signal_interval_seconds: float | None = None,
) -> dict[str, Any]:
    """Build a valid scorecard shell."""

    scorecard = {
        "metadata": {
            "source_video": source_video.name,
            **asdict(metadata),
            "sampling_interval_seconds": sampling_interval_seconds,
        },
        "frames": [],
    }

    if motion_signal_interval_seconds is not None:
        scorecard["metadata"]["motion_signal_interval_seconds"] = motion_signal_interval_seconds

    if raw_motion_trajectory is not None:
        scorecard["raw_motion_trajectory"] = raw_motion_trajectory.to_rows()

    if motion_signal is not None:
        scorecard["motion_signal"] = motion_signal.to_rows(motion_signal_interval_seconds)

    return scorecard


def write_scorecard(scorecard: dict[str, Any], output_path: Path) -> None:
    """Write a scorecard to disk as pretty-printed JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(scorecard, output_file, indent=2)
        output_file.write("\n")
