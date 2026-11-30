# Confidence-Guided CNN Refinement of Classical Stereo Matching

ABE 6165 (Computer Vision in Agriculture) course project. Refines OpenCV SGBM
disparity on KITTI Stereo 2015 with a small U-Net that predicts a residual correction,
guided by reliability cues. See `CLAUDE.md` for the full plan and dataset rules.

## Setup (macOS, Apple Silicon)
```bash
~/miniforge3/bin/python3.12 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.txt
export KITTI_ROOT=/path/to/data_scene_flow/training   # folder holding image_2, image_3, disp_noc_0, disp_occ_0
```
`--only-binary` matters: without it pip may try to compile OpenCV from source (~1 hour).

## Usage
```bash
.venv/bin/pytest                          # run all tests
.venv/bin/python scripts/inspect_data.py  # dataset statistics
```
