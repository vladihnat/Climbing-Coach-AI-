#!/usr/bin/env python3
"""
Climb AI — Wall Pose Analysis
===============================
Entry point.  Run with:

    python main.py                        # webcam (default)
    python main.py --input video.mp4      # video file
    python main.py --input 0 --no-preview # headless, save to output.mp4
"""

from __future__ import annotations

import argparse
import sys

from config.settings import CFG
from pipeline.analyzer import PoseAnalyzer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Climb AI — Wall Pose Analysis")

    p.add_argument(
        "--input", "-i",
        default=CFG.pipeline.input_source,
        help="Webcam index (e.g. 0) or path to a video file.",
    )
    p.add_argument(
        "--output", "-o",
        default=CFG.pipeline.output_path,
        help="Path for the annotated output video.",
    )
    p.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable the live preview window.",
    )
    p.add_argument(
        "--wall-x",
        type=float,
        default=CFG.wall.wall_x_normalized,
        help="Normalised x-position of the wall (0-1). Default 0.95.",
    )
    p.add_argument(
        "--wall-side",
        choices=["left", "right"],
        default=CFG.wall.reference_side,
        help="Which side of the frame the wall is on.",
    )
    p.add_argument(
        "--no-csv",
        action="store_true",
        help="Disable CSV metric logging.",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Patch the global config with CLI overrides
    CFG.pipeline.input_source = args.input
    CFG.pipeline.output_path = args.output
    CFG.pipeline.show_preview = not args.no_preview
    CFG.pipeline.log_csv = not args.no_csv
    CFG.wall.wall_x_normalized = args.wall_x
    CFG.wall.reference_side = args.wall_side

    print("╔══════════════════════════════════════╗")
    print("║   Climb AI — Wall Pose Analysis      ║")
    print("╚══════════════════════════════════════╝")
    print(f"  Input  : {CFG.pipeline.input_source}")
    print(f"  Wall   : x={CFG.wall.wall_x_normalized} ({CFG.wall.reference_side})")
    print(f"  Preview: {'on' if CFG.pipeline.show_preview else 'off'}")
    print(f"  CSV log: {'on' if CFG.pipeline.log_csv else 'off'}")
    print()

    analyzer = PoseAnalyzer()
    try:
        analyzer.run()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
