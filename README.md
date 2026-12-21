# Computer Vision - IMLS-SLAM

Original paper:
> J.-E. Deschaud, "IMLS-SLAM: scan-to-model matching based on 3D data", ICRA 2018

Team:
- Ben Aerts - ben.aerts@vub.be
- Bavo Bogaerts - bavo.bogaerts@vub.be
- Jules De Rop - jules.de.rop@vub.be

## Instructions

> Requirements: CMake 3.17 or later, a C++17 compiler with OpenMP, and python3 with numpy and matplotlib (`requirements.txt`).

The following command downloads all 271 scans of KITTI sequence 04 (the shortest of 00-10, about 0.5 GB) into `data/`, runs the algorithm and post-processing, and evaluates the result. The poses are written to `results/poses/` and the scores to `results/metrics.csv`.

```
bash run.sh
```

Expected result: the 04 row of the Improved columns in [Results](#results), printed as `sequence 04: 271 frames, 0.23 %, 0.0009 deg/m`.

- Other sequences and lengths: `SEQUENCES="00 05" FRAMES=200 bash run.sh` runs the first 200 frames of 00 and 05. Leave out `FRAMES` to run whole sequences; only whole sequences match the table.
- Report figures (about 15 min, needs KITTI 00-10 in `data/` and `slam` built by `run.sh`): `python3 tools/report_figures.py --slam build/run/slam`

## Results

- Paper: Table I of the paper.
- Basic: our implementation with the paper's settings (0.22 deg, no post-processing).
- Improved: 0.18 deg, then heading drift and crab angle removed after the run.

`run.sh` reproduces the Improved columns.

| Sequence | Frames | Paper t_err (%) | Basic t_err (%) | Improved t_err (%) | Improved r_err (deg/m) |
|---|---|---|---|---|---|
| 00 | 4541 | 0.50 | 0.58 | 0.45 | 0.0016 |
| 01 | 1101 | 0.82 | 0.93 | 0.52 | 0.0012 |
| 02 | 4661 | 0.53 | 0.60 | 0.58 | 0.0013 |
| 03 | 801 | 0.68 | 0.81 | 0.60 | 0.0022 |
| 04 | 271 | 0.33 | 0.41 | 0.23 | 0.0009 |
| 05 | 2761 | 0.32 | 0.33 | 0.23 | 0.0010 |
| 06 | 1101 | 0.33 | 0.31 | 0.24 | 0.0011 |
| 07 | 1101 | 0.33 | 0.38 | 0.31 | 0.0017 |
| 08 | 4071 | 0.80 | 0.89 | 0.81 | 0.0016 |
| 09 | 1591 | 0.55 | 0.58 | 0.42 | 0.0011 |
| 10 | 1201 | 0.53 | 0.77 | 0.73 | 0.0016 |
| Mean of the 11 | | 0.52 | 0.60 | 0.47 | 0.0014 |
| All segments of 00-10 | 23201 | 0.55 | 0.62 | 0.52 | 0.0014 |

Measured on an AMD Ryzen 7 7800X3D (8 cores, 16 threads), at about 0.4 s per frame.

Our poses are in `kitti-results/`:

- `basic/`: the Basic run of 00-10
- `improved/final/`: the Improved run of 00-10 (`improved/slam/` is the same run before post-processing)
- `test/final/`: the Improved run of test sequences 11-21, unscored because KITTI publishes no ground truth for them (`test/slam/` before post-processing)

## Codemap

```
|-- run.sh                    build, fetch KITTI, run, score
|-- code/
|   |-- main.cpp
|   |-- KittiLoader           read a KITTI scan
|   |-- Point3D.h             point type and the KD-tree over a scan
|   |-- GroundDetection       ground points by voxel growing
|   |-- SmallObjectRemoval    drop small clusters
|   |-- Transforms            constant-velocity pose prediction
|   |-- FeatureExtractor      normals, planarity a2D, observability samples
|   |-- MapManager            voxel map of the last 100 scans
|   |-- ImlsMatcher           IMLS projection and point-to-plane steps
|-- tools/
|   |-- postprocess.py        remove heading drift and crab angle
|   |-- evaluate.py           KITTI drift metric
|   |-- fetch_kitti.py        download KITTI scans
|   |-- plot.py               figures of a run
|   |-- report_figures.py     figures of the report
|-- data/                     KITTI downloads (README-data.txt)
|-- kitti-results/            our poses for KITTI 00-21
|-- report/                   report source
|-- algorithm.txt             pseudocode
|-- paper.pdf
```
