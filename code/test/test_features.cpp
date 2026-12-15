#include "FeatureExtractor.h"
#include "MapManager.h"
#include "Point3D.h"
#include "check.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

// Helper to generate a synthetic corridor (ground plane + left/right walls).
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

// Computes normals for the corridor scan at the origin and adds it to the map.
std::vector<Point3D> addFirstScan(FeatureExtractor& extractor, MapManager& map_manager) {
    auto scan1 = generateCorridorScan(0.0);
    extractor.computeNormalsAndPlanarity(scan1, 10);
    map_manager.addScan(scan1);
    return scan1;
}

void testInitialMapPopulation(FeatureExtractor& extractor, MapManager& map_manager) {
    std::cout << "[1] Adding the first scan (at y = 0) to an empty map..." << std::endl;
    const auto scan1 = addFirstScan(extractor, map_manager);
    std::cout << "    Map point count: " << map_manager.totalPoints() << std::endl;
    CHECK(map_manager.totalPoints() == scan1.size());
}

void testObservabilitySampling(FeatureExtractor& extractor, MapManager& map_manager) {
    std::cout << "[2] Sampling a second scan (vehicle moved to y = 0.5)..." << std::endl;
    addFirstScan(extractor, map_manager);
    auto scan2 = generateCorridorScan(0.5);
    extractor.computeNormalsAndPlanarity(scan2, 10);

    std::vector<Point3D> sampled_points = extractor.selectObservabilitySamples(scan2, map_manager, Eigen::Isometry3d::Identity());
    std::cout << "    Selected " << sampled_points.size() << " observability samples out of "
              << scan2.size() << " points." << std::endl;

    CHECK(!sampled_points.empty() && sampled_points.size() <= 900);
}

void testRadiusQuery(FeatureExtractor& extractor, MapManager& map_manager) {
    std::cout << "[3] Radius query around a map point..." << std::endl;
    addFirstScan(extractor, map_manager);
    Eigen::Vector3d test_query(0.0, 2.0, 0.0);
    std::vector<Point3D> neighbors;
    double query_radius = 0.20;

    map_manager.queryRadius(test_query, query_radius, neighbors);
    std::cout << "    Queried points within r = " << query_radius << " m around [0, 2, 0]."
              << std::endl;
    std::cout << "    Found " << neighbors.size() << " map neighbors." << std::endl;

    CHECK(!neighbors.empty());
    if (!neighbors.empty()) {
        std::cout << "    Sample Neighbor Normal: [" << neighbors[0].normal.transpose()
                  << "] | a2D: " << std::fixed << std::setprecision(4) << neighbors[0].a2d
                  << std::endl;
    }
}

void testOutlierRejection(FeatureExtractor& extractor, MapManager& map_manager) {
    std::cout << "[4] Outlier rejection with hasCloseNeighbor..." << std::endl;
    addFirstScan(extractor, map_manager);
    Eigen::Vector3d inlier_pt(0.0, 2.0, 0.0);
    Eigen::Vector3d outlier_pt(50.0, 50.0, 50.0);

    bool inlier_result = map_manager.hasCloseNeighbor(inlier_pt, 0.20);
    bool outlier_result = map_manager.hasCloseNeighbor(outlier_pt, 0.20);

    CHECK(inlier_result);
    CHECK(!outlier_result);
}

} // namespace

// Runs one test on a fresh extractor and an empty map.
static void runWithFreshMap(void (*test)(FeatureExtractor&, MapManager&)) {
    FeatureExtractor extractor(100 /* s samples per list */, 0.20 /* r_max */);
    MapManager map_manager(100 /* max scans in window */, 1000 /* max points per scan */);

    test(extractor, map_manager);
}

int main() {
    runWithFreshMap(testInitialMapPopulation);
    runWithFreshMap(testObservabilitySampling);
    runWithFreshMap(testRadiusQuery);
    runWithFreshMap(testOutlierRejection);

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
