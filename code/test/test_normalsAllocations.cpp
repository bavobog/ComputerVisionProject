// Guard test: FeatureExtractor::computeNormalsAndPlanarity's operator new calls are bounded by
// the thread count and do not grow with the number of points.
#include "code/FeatureExtractor.h"
#include "code/bench/AllocCounter.h"
#include "code/test/check.h"

#include <omp.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {

// A wavy surface sampled on a grid, so every neighbourhood has a well-defined plane.
std::vector<Point3D> syntheticScan(int side) {
    std::vector<Point3D> scan;
    for (int i = 0; i < side; ++i) {
        for (int j = 0; j < side; ++j) {
            Point3D pt;
            pt.position = Eigen::Vector3d(0.1 * i, 0.1 * j, 0.2 * std::sin(0.3 * i) * std::cos(0.2 * j));
            pt.normal = Eigen::Vector3d::Zero();
            scan.push_back(pt);
        }
    }
    return scan;
}

std::uint64_t allocationsPerCall(std::vector<Point3D>& scan) {
    const AllocSnapshot before = allocSnapshot();
    FeatureExtractor::computeNormalsAndPlanarity(scan, 10);
    return (allocSnapshot() - before).count;
}

} // namespace

int main() {
    // Per thread: the neighbour index and distance buffers. Once per call: the kd-tree's index
    // vector. nanoflann's tree nodes come from malloc, which AllocCounter does not see.
    const std::uint64_t bound = (2 * static_cast<std::uint64_t>(omp_get_max_threads()) + 1) * kAllocsPerVector;

    std::vector<Point3D> small = syntheticScan(45);  // 2,025 points
    std::vector<Point3D> large = syntheticScan(90);  // 8,100 points
    const std::uint64_t smallCount = allocationsPerCall(small);
    const std::uint64_t largeCount = allocationsPerCall(large);
    std::cout << omp_get_max_threads() << " threads, bound " << bound << ": " << small.size() << " points -> "
              << smallCount << " operator new calls, " << large.size() << " points -> " << largeCount << "\n";

    CHECK(smallCount <= bound);
    CHECK(largeCount <= bound);

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
