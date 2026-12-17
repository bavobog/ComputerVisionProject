# ComputerVisionProject
The project for the  computer vision course, implementing the IMLS-SLAM: scan-to-model matching based on 3D data paper.

## Differences from the paper

### Scan normals use a fixed 10-point neighbourhood

Section IV of the paper keeps for every point "the planar scalar a2D of its neighborhood, as defined by [12]", where [12] is Demantke et al., "Dimensionality based scale selection in 3D lidar point clouds" (2011). The paper gives no neighbourhood size, and [12] picks one per point by minimising the entropy of the dimensionality features. We compute each scan normal and a2D from the 10 nearest neighbours (`k_neighbors = 10` in `code/FeatureExtractor.h`), so for many KITTI points all 10 neighbours lie on one scan line and the neighbourhood looks linear ([#35](https://github.com/bavobog/ComputerVisionProject/issues/35)). [#39](https://github.com/bavobog/ComputerVisionProject/pull/39) implemented the scale selection of [12] and, in one run each on KITTI sequences 00 and 04, showed no clear drift difference. It took 849 ms per frame instead of 814 ms and added about 200 lines of code, so we did not merge it.

### The map is kept between scans in a voxel grid

Section VI-C of the paper says that "at every scan, we compute a new k-d tree from the whole point cloud Pk" and that "When n = 100, it takes 1 s per sweep", out of the 1.25 s per scan the whole SLAM takes. We follow its suggestion of "keeping the k-d tree between scans by only removing points from the oldest scan and adding points from the previous scan", but keep the map in a 0.2 m voxel grid instead of a k-d tree (`code/MapManager.h`, `code/MapManager.cpp`). The grid returns exactly the same neighbour sets as the k-d tree on 978,056 queries from sequence 00, and the same neighbour counts as a brute-force search at frames spread over all of sequences 01 and 02, so the method is unchanged. Only the order in which neighbours are visited differs, which changes sums in their last bits. Our per-scan times are therefore not comparable one-to-one with the paper's 1.25 s.
