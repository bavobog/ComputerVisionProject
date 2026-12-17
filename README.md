# ComputerVisionProject
The project for the  computer vision course, implementing the IMLS-SLAM: scan-to-model matching based on 3D data paper.

## Differences from the paper

### Scan normals use a fixed 10-point neighbourhood

Section IV of the paper keeps for every point "the planar scalar a2D of its neighborhood, as defined by [12]", where [12] is Demantke et al., "Dimensionality based scale selection in 3D lidar point clouds" (2011). The paper gives no neighbourhood size, and [12] picks one per point by minimising the entropy of the dimensionality features. We compute each scan normal and a2D from the 10 nearest neighbours (`k_neighbors = 10` in `code/FeatureExtractor.h`), so for many KITTI points all 10 neighbours lie on one scan line and the neighbourhood looks linear ([#35](https://github.com/bavobog/ComputerVisionProject/issues/35)). [#39](https://github.com/bavobog/ComputerVisionProject/pull/39) implemented the scale selection of [12] and, in one run each on KITTI sequences 00 and 04, showed no clear drift difference. It took 849 ms per frame instead of 814 ms and added about 200 lines of code, so we did not merge it.
