#include "FeatureExtractor.h"
#include "MapManager.h"
#include "Transforms.h"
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
    MapManager map_manager(100 /* max scans in window */);
    map_manager.addScan(transformScan(generateCorridorScan(0.0), Eigen::Isometry3d::Identity()));

    std::vector<Point3D> scan = generateCorridorScan(0.5);
    computeNormalsAndPlanarity(scan, 10);
    const std::vector<Point3D> sampled_points =
        selectObservabilitySamples(scan, map_manager, Eigen::Isometry3d::Identity(), 100 /* s per list */, 0.20 /* r_max */);
    std::cout << "    Selected " << sampled_points.size() << " observability samples out of "
              << scan.size() << " points." << std::endl;
    CHECK(!sampled_points.empty() && sampled_points.size() <= 900);

    std::cout << "Random sampling the same scan..." << std::endl;
    std::mt19937 rng(1);
    const std::vector<Point3D> random_points =
        selectRandomSamples(scan, map_manager, Eigen::Isometry3d::Identity(), 50, 0.20, rng);
    CHECK(random_points.size() == 50);
    for (const Point3D& p : random_points) CHECK(map_manager.hasCloseNeighbor(p.position, 0.20));

    MapManager far_map(1);
    far_map.addScan({Eigen::Vector3d(1000, 0, 0)});
    CHECK(selectRandomSamples(scan, far_map, Eigen::Isometry3d::Identity(), 900, 0.20, rng).empty());
    CHECK(selectRandomSamples(scan, map_manager, Eigen::Isometry3d::Identity(), 10 * scan.size(), 0.20, rng).size() <=
          scan.size());

    return report();
}
