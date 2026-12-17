#include "FeatureExtractor.h"
#include "MapManager.h"
#include "check.h"

#include <iostream>
#include <vector>

namespace {

// A synthetic corridor: a ground plane and a wall on each side.
std::vector<Point3D> generateCorridorScan(double y_offset) {
    std::vector<Point3D> scan;

    // 1. Ground Plane (Z = 0, X in [-4, 4], Y in [y_offset, y_offset + 10])
    for (double x = -4.0; x <= 4.0; x += 0.5) {
        for (double y = y_offset; y <= y_offset + 10.0; y += 0.5) {
            Point3D pt;
            pt.position = Eigen::Vector3d(x, y, 0.0);
            scan.push_back(pt);
        }
    }

    // 2. Left Wall (X = -4, Y in [y_offset, y_offset + 10], Z in [0, 3])
    for (double y = y_offset; y <= y_offset + 10.0; y += 0.5) {
        for (double z = 0.5; z <= 3.0; z += 0.5) {
            Point3D pt;
            pt.position = Eigen::Vector3d(-4.0, y, z);
            scan.push_back(pt);
        }
    }

    // 3. Right Wall (X = 4, Y in [y_offset, y_offset + 10], Z in [0, 3])
    for (double y = y_offset; y <= y_offset + 10.0; y += 0.5) {
        for (double z = 0.5; z <= 3.0; z += 0.5) {
            Point3D pt;
            pt.position = Eigen::Vector3d(4.0, y, z);
            scan.push_back(pt);
        }
    }

    return scan;
}

} // namespace

int main() {
    std::cout << "Sampling a corridor scan against the same corridor 0.5 m behind it..." << std::endl;
    FeatureExtractor extractor(100 /* s samples per list */, 0.20 /* r_max */);
    MapManager map_manager(100 /* max scans in window */, 1000 /* max points per scan */);
    map_manager.addScan(generateCorridorScan(0.0));

    std::vector<Point3D> scan = generateCorridorScan(0.5);
    extractor.computeNormalsAndPlanarity(scan, 10);
    const std::vector<Point3D> sampled_points =
        extractor.selectObservabilitySamples(scan, map_manager, Eigen::Isometry3d::Identity());
    std::cout << "    Selected " << sampled_points.size() << " observability samples out of "
              << scan.size() << " points." << std::endl;
    CHECK(!sampled_points.empty() && sampled_points.size() <= 900);

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
