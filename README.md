# ComputerVisionProject
A reproduction of J.-E. Deschaud, "IMLS-SLAM: scan-to-model matching based on 3D data", ICRA 2018 (`paper.pdf`), for the Computer Vision course, by Ben Aerts, Bavo Bogaerts and Jules De Rop. The pseudocode is in `algorithm.txt` and the report in `report/`.

## How to run

```
bash run.sh
```

`run.sh` builds `slam`, downloads the first 100 scans of KITTI sequence 00 into `data/`, runs `slam` and `tools/postprocess.py`, and scores the result. It writes the poses, `metrics.csv`, plots in `figures/` and the wall times in `run_info.txt` to a fresh `results/`. On a Ryzen 7 7800X3D (16 threads) it takes about 35 s, 27 s of it in `slam`. The first run also downloads about 190 MB.

- Other sequences and lengths: `SEQUENCES="00 05" FRAMES=200 bash run.sh`. `FRAMES=5000` runs whole sequences.
- Requirements: CMake 3.17 or later, a C++17 compiler with OpenMP, and python3 with numpy and matplotlib (`requirements.txt`).
- Unit tests: build with CMake and run `ctest` in the build directory.
- Report figures: `python3 tools/report_figures.py` rewrites `report/figures/` in about 15 min. It needs `build/Release/slam`, from `cmake -S . -B build/Release -DCMAKE_BUILD_TYPE=Release && cmake --build build/Release --target slam`.
- Ablations of section VI-B (n, s, small-object removal, random sampling): `python3 tools/ablations.py run` runs every config on 00-10 into `kitti-results/ablations/`, about 7 h, and can be stopped and restarted at any time. `python3 tools/ablations.py score` writes `kitti-results/ablations/summary.csv`. The `slam` flags are in its usage text.
- Hand-in zip: `bash tools/package.sh` writes `dist/imls-slam.zip`, with a `results/` scored and plotted from our 00-10 poses in `kitti-results/fixes/final/`. It needs all scans of 00-10 in `data/`. `run.sh` replaces that `results/` with its own run.

## Where the paper's sections are in the code

- `code/main.cpp`: the loop over scans, and the vertical-angle correction for KITTI (section VI-B, 0.18 deg instead of 0.22)
- `code/KittiLoader`: loading a KITTI scan; `code/Point3D.h`: the point type and the KD-tree over a scan that every step searches
- `code/GroundDetection`: ground points by voxel growing, after [9] (section III)
- `code/SmallObjectRemoval`: clusters of points closer than 0.5 m, and removal of those smaller than 14 x 14 x 4 m (section III)
- `code/Transforms`: the constant-velocity pose prediction (section III), and moving a scan into the world frame
- `code/FeatureExtractor`: scan normals, planarity a2D, and the samples from the nine observability lists (section IV)
- `code/MapManager`: the map of the last 100 scans and its neighbour searches (section V, kept between scans as section VI-C suggests)
- `code/ImlsMatcher`: projection onto the IMLS surface and the point-to-plane ICP steps (section V)
- `tools/postprocess.py`: removes slam's heading drift and crab angle after the run (not in the paper)

## Results on KITTI 00-10

The table gives the translation drift t_err in % per sequence, scored by `tools/evaluate.py` with the KITTI devkit metric. The paper column is its Table I. The 9eb89af column is `slam` at commit 9eb89af with the paper's 0.22 deg. The last column adds the three corrections in [Differences from the paper](#differences-from-the-paper), as `run.sh` runs them. All poses and per-frame stage times are in `kitti-results/`.

| Sequence | Paper | Ours (9eb89af) | +0.18 deg, heading drift and crab removed |
|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.452 |
| 01 | 0.82 | 0.930 | 0.515 |
| 02 | 0.53 | 0.596 | 0.582 |
| 03 | 0.68 | 0.813 | 0.599 |
| 04 | 0.33 | 0.405 | 0.234 |
| 05 | 0.32 | 0.326 | 0.230 |
| 06 | 0.33 | 0.311 | 0.236 |
| 07 | 0.33 | 0.378 | 0.313 |
| 08 | 0.80 | 0.888 | 0.807 |
| 09 | 0.55 | 0.579 | 0.420 |
| 10 | 0.53 | 0.774 | 0.728 |
| Mean of the 11 | 0.52 | 0.598 | 0.465 |
| All segments of 00-10 | 0.55 | 0.622 | 0.523 |
| Rotation, all segments (deg/m) | 0.0015 | 0.0021 | 0.0014 |

The paper's "0.55% drift in translation and 0.0015 deg/m error in rotation" is over all segments, so compare it with the last two rows. The three corrections were tuned on 00-10 itself, so the last column is not a held-out result. 02, 08 and 10 stay above the paper's per-sequence numbers.

At 9eb89af, on the 7800X3D with 3 sequences running at once, `slam` took 115 s (04) to 1816 s (02) per sequence, or 0.33 to 0.42 s per frame. About 75 % of each frame is ground detection and small-object removal.

`kitti-results/test/` holds our poses for the test sequences 11-21, made like the last column at commit 61f91b9, with wall times in `wall_times.csv`. They have no score, because KITTI publishes no ground truth for 11-21.

## Differences from the paper

### Scan normals use a fixed 10-point neighbourhood

The paper takes a2D from [12], which sizes each point's neighbourhood by entropy. We use the 10 nearest neighbours (`k_neighbors` in `code/FeatureExtractor.h`). The method of [12] showed no clear drift change on 00 and 04, so we did not merge it ([#39](https://github.com/bavobog/ComputerVisionProject/pull/39)).

### The map is a voxel grid kept between scans

The paper rebuilds a k-d tree of the map at every scan. We keep the map between scans in 0.2 m voxels, as section VI-C suggests (`code/MapManager`). The grid returns the same neighbours as the k-d tree on 978,056 queries from 00, but our per-scan times are not comparable with the paper's 1.25 s.

### Frame 1 is matched with a wide radius first

The paper does not say how it finds the first step, when no velocity exists yet. We match frame 1 once with r = 1.0 m (`kFirstStepRadius` in `code/main.cpp`), then with the paper's 0.20 m. On 200 frames of 00 this lowered the drift from 1.56 % to 1.46 % ([#28](https://github.com/bavobog/ComputerVisionProject/pull/28)).

### KITTI points are raised by 0.18 deg, not 0.22 deg

With the paper's 0.22 deg our poses pitch down by about 1.4 mdeg per metre. We fitted 0.18 deg (`kVerticalAngleCorrection` in `code/main.cpp`) on ground truth from 00-10. On 00-10 the drift of all segments goes from 0.622 % to 0.582 % and the rotation error from 0.0021 to 0.0018 deg/m ([#59](https://github.com/bavobog/ComputerVisionProject/pull/59)).

### slam's heading drift is removed after the run

The paper uses slam's poses as they are. Our heading drifts by about -1 mdeg per metre, so `tools/postprocess.py` turns back every step shorter than 1.5 m at a fixed rate per recording day (`HEADING_DRIFT`). Each rate comes from loop closures on the other recording days. We picked the 1.5 m cutoff after scoring on ground truth. The rotation error goes from 0.0018 to 0.0014 deg/m, but the drift of all segments rises from 0.582 % to 0.602 % ([#63](https://github.com/bavobog/ComputerVisionProject/pull/63)).

### slam's crab angle is removed after the run

slam's straight steps head 0.23 to 0.34 deg left of the car's x axis. `tools/postprocess.py` then rotates every step's translation back by the sequence's crab angle, the length-weighted mean heading of its straight steps (`remove_crab`). We chose the whole-sequence mean over a running mean after scoring on ground truth. The drift of all segments goes from 0.602 % to 0.523 %, and the mean of the 11 from 0.568 % to 0.465 % ([#61](https://github.com/bavobog/ComputerVisionProject/pull/61)). Only 10 ends worse than with the 0.18 deg fix alone (0.658 %).
