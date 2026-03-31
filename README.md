# Climbing Coach AI — Wall Pose Analysis

A computer vision project for analyzing **rock climbing technique from video footage** and turning movement data into **actionable feedback for climbers**.

This repository is the foundation of a climbing-specific coaching system: the current pipeline extracts pose landmarks from video, computes biomechanical metrics, overlays feedback on frames, and logs results for downstream analysis. The long-term goal is to move from **rule-based technique assessment** to **machine learning models** that can recognize movement patterns and generate richer climbing feedback.

Built from the first implementation and project handoff summary.

---

## Vision

Climbing technique is hard to quantify from raw video, yet many of the movement cues coaches use are visible and measurable:

- **Hip-to-wall proximity**
- **Body positioning and torso lean**
- **Force / movement direction proxies**
- **Arm extension and efficiency**
- **Hip rotation and drop-knee patterns**
- **Movement smoothness and center-of-mass trajectory**

The objective of this project is to turn those cues into a structured computer vision system that can:

1. **Analyze climbing footage frame by frame**
2. **Compute climbing-specific metrics**
3. **Detect technique issues**
4. **Generate coaching-style feedback**
5. **Evolve toward learned models for pattern recognition**

---

## Current Status

The current pipeline already runs end-to-end:

- reads a video file
- runs **MediaPipe Pose** on each frame
- extracts key landmarks
- computes the first climbing metric (**hip-to-wall proximity**)
- overlays visual feedback onto the video
- exports an annotated output video
- logs metrics to CSV

### Current metric implemented

The first metric is a redesigned **HipWallDistance** score.

Instead of using a naive pixel distance to a fixed wall line, the new implementation combines two signals into a **0–1 wall proximity score**:

- **Torso lean angle (70%)**\
  Measures how upright the climber’s torso is relative to vertical.
- **Shoulder width ratio (30%)**\
  Uses foreshortening as a proxy for camera-relative body orientation.

This produces a more biomechanically meaningful signal than the initial hardcoded approach, although it still needs validation on real climbing footage.

---

## Tech Stack

- **Python 3.11**
- **MediaPipe 0.10.11** for pose estimation
- **OpenCV** for video I/O and rendering
- **NumPy** for numerical computation
- **WSL2 + WSLg** development environment on Windows
- Planned next steps:
  - **scikit-learn** for early classification experiments
  - **PyTorch** for later learned models

> MediaPipe is intentionally pinned to `0.10.11` because newer versions removed the `mp.solutions` API used in this codebase.

---

## Repository Structure

```text
ClimbAI/
├── config/
│   ├── __init__.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── pose_estimator.py
│   └── landmark_extractor.py
├── metrics/
│   ├── __init__.py
│   ├── base_metric.py
│   └── hip_wall_distance.py
├── pipeline/
│   ├── __init__.py
│   └── analyzer.py
├── visualization/
│   ├── __init__.py
│   └── overlay.py
├── utils/
│   ├── __init__.py
│   └── geometry.py
├── main.py
├── requirements.txt
└── session_handoff.md
```

### Folder roles

- **`config/`** — central configuration and tunable thresholds
- **`core/`** — pose backend wrapper and landmark extraction
- **`metrics/`** — climbing metrics built on a common metric contract
- **`pipeline/`** — video processing orchestration
- **`visualization/`** — skeleton, HUD, and metric overlays
- **`utils/`** — shared geometry helpers
- **`main.py`** — CLI entry point

---

## Architecture Principles

A few design choices are intentional and should stay stable as the project grows:

- **Metrics are modular**\
  Every new climbing metric should live in its own file inside `metrics/` and subclass `BaseMetric`.

- **Configuration is centralized**\
  All thresholds and tuneable values should come from `config/settings.py` through the shared `CFG` object.

- **The metrics layer is backend-agnostic**\
  Metrics consume `ExtractedLandmarks`, not raw MediaPipe objects.

- **Rule-based first, ML later**\
  The project prioritizes validating the biomechanics and pipeline before introducing trained models.

This keeps the codebase easier to extend, debug, and benchmark.

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ClimbAI
```

### 2. Create / activate your environment

```bash
conda create -n compVisionEnv python=3.11 -y
conda activate compVisionEnv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Recommended OpenCV setup for WSLg preview

If live preview renders as a black window under WSLg, replace the standard OpenCV package:

```bash
pip uninstall opencv-python -y
sudo apt-get update && sudo apt-get install -y libgtk-3-dev
pip install opencv-contrib-python
```

---

## Usage

From the project root:

```bash
conda activate compVisionEnv
export DISPLAY=:0
export QT_LOGGING_RULES="qt.qpa.fonts.warning=false"
```

### Process a video

```bash
python main.py -i data/ytClips/videoplayback.mp4
```

### Run headless (no preview)

```bash
python main.py -i data/ytClips/videoplayback.mp4 --no-preview
```

### CLI options

- `--input` / `-i` — input video path
- `--output` / `-o` — output video path
- `--no-preview` — disable live preview window
- `--wall-x` — wall position override
- `--wall-side` — wall side override
- `--no-csv` — disable CSV logging

---

## Outputs

Running the pipeline produces:

- **`output.mp4`** — annotated climbing video
- **`metrics_log.csv`** — per-frame metrics log

CSV format currently includes:

- frame index
- timestamp
- metric name
- value
- zone
- coaching message

---

## Example Development Roadmap

### Phase 1 — Metric validation

- validate the hip-to-wall metric on real climbing footage
- tune thresholds and fusion weights
- test different camera angles and route styles

### Phase 2 — More climbing-specific metrics

- arm extension ratio
- hip rotation / drop-knee detection
- center-of-mass trajectory smoothness
- movement efficiency proxies

### Phase 3 — Feedback generation

- aggregate metric signals across a climb
- generate session-level summaries
- surface technique corrections in natural language

### Phase 4 — Learning-based models

- use collected metric logs and labeled examples
- train classifiers for movement patterns
- move toward PyTorch-based video or sequence models

---

## Known Limitations

- The new hip-to-wall metric is **implemented but not yet validated extensively** on real climbing footage.
- Overhangs can confuse torso-based interpretation because leaning away from the wall may be correct.
- Strong occlusions reduce landmark reliability.
- Front-facing camera angles can weaken some geometric signals.
- Live preview on WSLg may require the GTK-based OpenCV setup described above.

---

## Why this project is interesting

Most generic pose estimation systems stop at body tracking. This repository focuses on something more specific:

**turning pose estimation into climbing coaching.**

That means combining:

- computer vision
- biomechanics-inspired feature design
- climbing-specific heuristics
- interpretable feedback generation
- future ML-driven pattern recognition

This is both a technical CV project and a practical tool for climbers.

---

## Next Priorities

- validate the current metric on multiple clips
- update `requirements.txt` to use `opencv-contrib-python`
- add a second metric
- build a `feedback/` layer for session summaries
- prepare the data flow needed for future supervised / deep learning models

---

## Notes

This README is based on the initial implementation summary in `session_handoff.md`, which documents the first architecture, design choices, blockers, and near-term roadmap.

Reference: fileciteturn0file0L1-L176

