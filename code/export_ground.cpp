// Runs ground and small-object detection on one KITTI scan and writes the labelled points for
// tools/visualize_ground.py: one "x y z isGround isSmallObject" line per point.
#include "GroundDetection.h"
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "SmallObjectRemoval.h"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <scan.bin> <out.txt>\n", argv[0]);
        return 2;
    }

    try {
        const PointCloud cloud = loadKittiScan(argv[1]);
        PointCloudAdaptor adaptor(cloud);
        const KDTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        SmallObjectWorkspace workspace(cloud.points.size());

        // Export before any removal, so workspace.data still lines up with the cloud's points
        const SmallObjectStats stats = detectGroundAndSmallObjects(cloud, tree, workspace);
        exportGround(cloud, workspace.data, argv[2]);

        std::fprintf(stderr, "%zu points, %zu ground in %zu regions, %zu clusters, %zu small-object points\n",
                     stats.points, stats.ground.points, stats.ground.regions, stats.clusters,
                     stats.removed_points);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", argv[0], e.what());
        return 1;
    }
    return 0;
}
