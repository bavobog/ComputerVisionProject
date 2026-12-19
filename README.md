# ComputerVisionProject
The project for the computer vision course, implementing the IMLS-SLAM: scan-to-model matching based on 3D data paper.

## How to run

```
bash run.sh
```

`run.sh` builds `slam` in Release, downloads the first 100 scans of KITTI sequence 00 with their calibration and ground truth into `data/`, runs `slam` on them, removes slam's heading drift with `tools/postprocess.py` and scores the result. It writes everything to a fresh `results/`: the estimated poses, the KITTI error in `metrics.csv`, trajectory, map and error plots in `figures/`, and the machine and wall times in `run_info.txt`. On a Ryzen 7 7800X3D (16 threads) a run takes about 35 s once the data is downloaded, 27 s of it in `slam`; the first run also downloads about 190 MB of scans. `SEQUENCES="00 05" FRAMES=200 bash run.sh` runs other sequences and lengths, and `FRAMES=5000` runs whole sequences. It needs CMake 3.17 or later, a C++17 compiler with OpenMP, and python3 with numpy and matplotlib (`requirements.txt`). To run the unit tests, build with CMake and run `ctest` in the build directory.

`python3 tools/report_figures.py` regenerates every figure in `report/figures/` from `kitti-results/`, the KITTI 00-10 ground truth, and the scans of 00 and 06, in about 15 min. It reruns `build/Release/slam` on the first 101 frames of 00, so build that first: `cmake -S . -B build/Release -DCMAKE_BUILD_TYPE=Release && cmake --build build/Release --target slam`.

## Where the paper's sections are in the code

- `code/main.cpp`: the loop over scans, and the vertical-angle correction for KITTI (section VI-B, 0.18 deg instead of 0.22)
- `code/KittiLoader`: loading a KITTI scan; `code/Point3D.h`: the point type and the KD-tree over a scan that every step searches
- `code/GroundDetection`: ground points by voxel growing, after [9] (section III)
- `code/SmallObjectRemoval`: clusters of points closer than 0.5 m, and removal of those smaller than 14 x 14 x 4 m (section III)
- `code/Transforms`: the constant-velocity pose prediction (section III), and moving a scan into the world frame
- `code/FeatureExtractor`: scan normals, planarity a2D, and the samples from the nine observability lists (section IV)
- `code/MapManager`: the map of the last 100 scans and its neighbour searches (section V, kept between scans as section VI-C suggests)
- `code/ImlsMatcher`: projection onto the IMLS surface and the point-to-plane ICP steps (section V)

## Results on KITTI 00-10

The table gives the translation drift t_err in % on the 11 KITTI training sequences, scored by `tools/evaluate.py` with the KITTI devkit metric (segments of 100 to 800 m that start every 10 frames). The paper column is Table I of the paper. Ours is commit 9eb89af, which includes [#47](https://github.com/bavobog/ComputerVisionProject/pull/47) (the whole scan goes into the map), run once on every whole sequence. The poses, the per-sequence numbers and the per-frame stage times (`slam --times`) are in `kitti-results/`. With fixes is `slam` with KITTI points raised by 0.18 deg ([#59](https://github.com/bavobog/ComputerVisionProject/pull/59)), followed by `tools/postprocess.py`, which removes slam's heading drift and crab angle ([#63](https://github.com/bavobog/ComputerVisionProject/pull/63), [#61](https://github.com/bavobog/ComputerVisionProject/pull/61)), as `run.sh` runs them; its poses before and after `tools/postprocess.py` are in `kitti-results/fixes/slam/` and `kitti-results/fixes/final/`.

| Sequence | Paper | Ours (9eb89af) | With fixes |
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

The paper's "0.55% drift in translation and 0.0015 deg/m error in rotation" averages over all segments of 00-10, as the devkit does, so compare it with the last two rows. With fixes, every sequence drifts less than at 9eb89af and the drift of all segments is below the paper's, though 02, 08 and 10 stay above the paper's per-sequence numbers. On a Ryzen 7 7800X3D with 3 sequences running at once, main took between 115 s (04) and 1816 s (02) per sequence, or 0.33 to 0.42 s per frame. About 75 % of each frame goes to ground detection and small-object removal.

Part of the error is likely in the ground truth (inferred from the per-frame steps). In the first 60 frames of 08, the ground truth climbs 18 to 19 cm per frame, also at frames 28 to 43 where the car moves only 1 to 5 cm forward. In 00 near frames 2115 and 2687, it swings up to 30 cm sideways per frame. Without the segments that start in the first 100 frames of 08, which are 3 % of them, 08 scores 0.81 % on main.

`kitti-results/test/` holds our poses for the test sequences 11-21, from commit 61f91b9 run the same way as the "With fixes" column: `slam/` before and `final/` after `tools/postprocess.py`, in the Velodyne frame, plus the wall time of each run in `wall_times.csv`. They have no score. KITTI publishes no ground truth for 11-21, and its test server accepts results only for papers about to be submitted, not for class projects.

## Differences from the paper

### Scan normals use a fixed 10-point neighbourhood

Section IV of the paper keeps for every point "the planar scalar a2D of its neighborhood, as defined by [12]", where [12] is Demantke et al., "Dimensionality based scale selection in 3D lidar point clouds" (2011). The paper gives no neighbourhood size, and [12] picks one per point by minimising the entropy of the dimensionality features. We compute each scan normal and a2D from the 10 nearest neighbours (`k_neighbors = 10` in `code/FeatureExtractor.h`), so for many KITTI points all 10 neighbours lie on one scan line and the neighbourhood looks linear ([#35](https://github.com/bavobog/ComputerVisionProject/issues/35)). [#39](https://github.com/bavobog/ComputerVisionProject/pull/39) implemented the scale selection of [12] and, in one run each on KITTI sequences 00 and 04, showed no clear drift difference. It took 849 ms per frame instead of 814 ms and added about 200 lines of code, so we did not merge it.

### The map is kept between scans in a voxel grid

Section VI-C of the paper says that "at every scan, we compute a new k-d tree from the whole point cloud Pk" and that "When n = 100, it takes 1 s per sweep", out of the 1.25 s per scan the whole SLAM takes. We follow its suggestion of "keeping the k-d tree between scans by only removing points from the oldest scan and adding points from the previous scan", but keep the map in a 0.2 m voxel grid instead of a k-d tree (`code/MapManager.h`, `code/MapManager.cpp`). The grid returns exactly the same neighbour sets as the k-d tree on 978,056 queries from sequence 00, and the same neighbour counts as a brute-force search at frames spread over all of sequences 01 and 02, so the method is unchanged. Only the order in which neighbours are visited differs, which changes sums in their last bits. Our per-scan times are therefore not comparable one-to-one with the paper's 1.25 s.

### Frame 1 is matched with a wide radius first

Section III of the paper predicts each pose from the two poses before it, and section VI says "For all experiments, we used ... r = 0.20 m (maximum distance for neighbors search)". The paper does not say how it finds the first step, when only one earlier pose exists. Our frame 1 match, started from the pose of frame 0, stopped at 0.199 m of a 0.860 m step, because only 337 of the 1985 forward-facing planar points passed the 0.20 m outlier check. Our code therefore runs one sampling and match pass at r = 1.0 m for frame 1 (`kFirstStepRadius` in `code/main.cpp`) and uses its result as the guess for the r = 0.20 m match. On 200 frames of KITTI sequence 00 this lowered drift from 1.56 % to 1.46 % ([#28](https://github.com/bavobog/ComputerVisionProject/pull/28)), and part of the remaining error at the start comes from the ground-truth poses of frames 1 to 14, which do not match the scans.

### KITTI points are raised by 0.18 deg, not 0.22 deg

Section VI-B of the paper raises every KITTI point by 0.22 deg as seen from the sensor, but with 0.22 deg our poses still pitch down by about 1.4 mdeg per metre on every sequence, and at 0.18 deg (`kVerticalAngleCorrection` in `code/main.cpp`) that drift is near zero. We fitted 0.18 deg on ground truth from slices of 00, 02, 04, 05, 07 and 08, and each recording day left out gives the same value; on 00-10 it lowers the drift of all segments from 0.622 % to 0.582 % and the rotation error from 0.0021 to 0.0018 deg/m ([#59](https://github.com/bavobog/ComputerVisionProject/pull/59)).

### slam's heading drift is removed after the run

The paper reports slam's poses as they come out. Our heading drifts by a steady rate of about -1 mdeg per metre (to the right) on every sequence, so `tools/postprocess.py`, which `run.sh` runs after `slam`, turns every step shorter than 1.5 m back by a constant rate per recording day: -0.967 mdeg/m for 00-02, -0.975 for 03 and -0.983 for 04-10 (`HEADING_DRIFT`). Each rate was measured once from loop closures on the other recording days, so no sequence's own ground truth set its rate; the 1.5 m cutoff was picked after runs scored on ground truth, since without it the highway sequence 01 gets worse. On 00-10 it lowers the rotation error from 0.0018 to 0.0014 deg/m but raises the drift of all segments from 0.582 % to 0.602 %, because the heading drift partly cancels slam's crab angle until that is removed as well ([#63](https://github.com/bavobog/ComputerVisionProject/pull/63)).

### slam's crab angle is removed after the run

The car drives along the sensor's x axis, but slam's straight steps head 0.23 to 0.34 deg to the left of it on every sequence, which costs about 0.5 % on every segment. After removing the heading drift, `tools/postprocess.py` therefore rotates every step's translation back by the sequence's crab angle: the length-weighted mean heading of its straight steps, those that turn less than 0.05 deg and move more than 0.3 m (`remove_crab`). The angle comes from slam's poses only, but taking it over the whole sequence rather than over the steps so far was chosen after runs scored on ground truth (0.523 % against 0.527 %). On 00-10, after the heading drift is removed, it lowers the drift of all segments from 0.602 % to 0.523 % and the mean of the 11 from 0.568 % to 0.465 %; the two steps together make every sequence but 10 (0.658 % to 0.728 %) better than with the 0.18 deg fix alone ([#61](https://github.com/bavobog/ComputerVisionProject/pull/61)).
