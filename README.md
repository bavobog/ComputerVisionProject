# ComputerVisionProject
The project for the computer vision course, implementing the IMLS-SLAM: scan-to-model matching based on 3D data paper.

## How to run

```
bash run.sh
```

`run.sh` builds `slam` in Release, downloads the first 100 scans of KITTI sequence 00 with their calibration and ground truth into `data/`, runs `slam` on them and scores the result. It writes everything to a fresh `results/`: the estimated poses, the KITTI error in `metrics.csv`, trajectory, map and error plots in `figures/`, and the machine and wall times in `run_info.txt`. On a Ryzen 7 7800X3D (16 threads) a run takes about 35 s once the data is downloaded, 27 s of it in `slam`; the first run also downloads about 190 MB of scans. `SEQUENCES="00 05" FRAMES=200 bash run.sh` runs other sequences and lengths, and `FRAMES=5000` runs whole sequences. It needs CMake 3.17 or later, a C++17 compiler with OpenMP, and python3 with numpy and matplotlib (`requirements.txt`). To run the unit tests, build with CMake and run `ctest` in the build directory.

## Where the paper's sections are in the code

- `code/main.cpp`: the loop over scans, and the 0.22 deg vertical-angle correction for KITTI (section VI-B)
- `code/PointCloud`, `code/PointCloudAdaptor`: loading a KITTI scan, and the KD-tree over it that ground detection and small-object removal search
- `code/GroundDetection`: ground points by voxel growing, after [9] (section III)
- `code/SmallObjectRemoval`: clusters of points closer than 0.5 m, and removal of those smaller than 14 x 14 x 4 m (section III)
- `code/Transforms`: the constant-velocity pose prediction (section III), and moving a scan into the world frame
- `code/FeatureExtractor`: scan normals, planarity a2D, and the samples from the nine observability lists (section IV)
- `code/MapManager`: the map of the last 100 scans and its neighbour searches (section V, kept between scans as section VI-C suggests)
- `code/ImlsMatcher`: projection onto the IMLS surface and the point-to-plane ICP steps (section V)

## Differences from the paper

### Scan normals use a fixed 10-point neighbourhood

Section IV of the paper keeps for every point "the planar scalar a2D of its neighborhood, as defined by [12]", where [12] is Demantke et al., "Dimensionality based scale selection in 3D lidar point clouds" (2011). The paper gives no neighbourhood size, and [12] picks one per point by minimising the entropy of the dimensionality features. We compute each scan normal and a2D from the 10 nearest neighbours (`k_neighbors = 10` in `code/FeatureExtractor.h`), so for many KITTI points all 10 neighbours lie on one scan line and the neighbourhood looks linear ([#35](https://github.com/bavobog/ComputerVisionProject/issues/35)). [#39](https://github.com/bavobog/ComputerVisionProject/pull/39) implemented the scale selection of [12] and, in one run each on KITTI sequences 00 and 04, showed no clear drift difference. It took 849 ms per frame instead of 814 ms and added about 200 lines of code, so we did not merge it.

### The map is kept between scans in a voxel grid

Section VI-C of the paper says that "at every scan, we compute a new k-d tree from the whole point cloud Pk" and that "When n = 100, it takes 1 s per sweep", out of the 1.25 s per scan the whole SLAM takes. We follow its suggestion of "keeping the k-d tree between scans by only removing points from the oldest scan and adding points from the previous scan", but keep the map in a 0.2 m voxel grid instead of a k-d tree (`code/MapManager.h`, `code/MapManager.cpp`). The grid returns exactly the same neighbour sets as the k-d tree on 978,056 queries from sequence 00, and the same neighbour counts as a brute-force search at frames spread over all of sequences 01 and 02, so the method is unchanged. Only the order in which neighbours are visited differs, which changes sums in their last bits. Our per-scan times are therefore not comparable one-to-one with the paper's 1.25 s.

### Frame 1 is matched with a wide radius first

Section III of the paper predicts each pose from the two poses before it, and section VI says "For all experiments, we used ... r = 0.20 m (maximum distance for neighbors search)". The paper does not say how it finds the first step, when only one earlier pose exists. Our frame 1 match, started from the pose of frame 0, stopped at 0.199 m of a 0.860 m step, because only 337 of the 1985 forward-facing planar points passed the 0.20 m outlier check. Our code therefore runs one sampling and match pass at r = 1.0 m for frame 1 (`kFirstStepRadius` in `code/main.cpp`) and uses its result as the guess for the r = 0.20 m match. On 200 frames of KITTI sequence 00 this lowered drift from 1.56 % to 1.46 % ([#28](https://github.com/bavobog/ComputerVisionProject/pull/28)), and part of the remaining error at the start comes from the ground-truth poses of frames 1 to 14, which do not match the scans.

### The map is built from the scan after small-object removal

Section III removes small objects "before matching the scan to the model map", and section V says "we can compute a new point cloud from raw data of the current scan ... We add that point cloud to the map point cloud". Section VI-B says Fig. 6 shows "the details of the environment (cars, poles)", and the figure has parked cars in it, so the paper most likely keeps small objects in the map. Our code adds the scan to the map after small-object removal (`code/main.cpp`), so the map has no cars. [#47](https://github.com/bavobog/ComputerVisionProject/pull/47) adds the full scan instead, and in one run each the two tie: drift 1.239 % against 1.227 % on 200 frames of sequence 00 and 0.380 % against 0.387 % on all 271 frames of sequence 04. The full KITTI 00-10 comparison is pending as experiment 6 in [#26](https://github.com/bavobog/ComputerVisionProject/issues/26), and we will update this entry with its result.
