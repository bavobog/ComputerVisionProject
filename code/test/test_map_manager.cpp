// MapManager keeps the last max_scans scans in a circular buffer. These checks drive the window
// through eviction and wrap-around and look at what the queries see.
#include "code/MapManager.h"
#include "code/test/check.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

// `count` points spaced 1 cm apart along x, starting at (x0, 0, 0).
std::vector<Point3D> lineScan(double x0, size_t count) {
    std::vector<Point3D> scan(count);
    for (size_t i = 0; i < count; ++i) {
        scan[i].position = Eigen::Vector3d(x0 + 0.01 * i, 0.0, 0.0);
        scan[i].a2d = x0;  // tags each point with its scan
    }
    return scan;
}

size_t neighboursOf(const MapManager& map, double x) {
    std::vector<Point3D> neighbors;
    map.queryRadius(Eigen::Vector3d(x, 0.0, 0.0), 0.1, neighbors);
    for (const Point3D& p : neighbors) CHECK(p.a2d == x);
    return neighbors.size();
}

void testWindowEvictsOldestScans() {
    std::cout << "[1] Window of 3 scans of at most 4 points, through eviction and wrap-around..." << std::endl;
    MapManager map(3, 4);
    CHECK(map.isEmpty());

    map.addScan(lineScan(10.0, 4));
    map.addScan(lineScan(20.0, 3));
    map.addScan(lineScan(30.0, 4));
    CHECK(map.totalPoints() == 11);

    map.addScan(lineScan(40.0, 4));  // evicts the scan at x = 10; this one wraps around the buffer
    CHECK(map.totalPoints() == 11);
    CHECK(neighboursOf(map, 10.0) == 0);
    CHECK(neighboursOf(map, 20.0) == 3);
    CHECK(neighboursOf(map, 30.0) == 4);
    CHECK(neighboursOf(map, 40.0) == 4);

    map.addScan(lineScan(50.0, 2));
    map.addScan(lineScan(60.0, 4));
    CHECK(map.totalPoints() == 10);
    CHECK(neighboursOf(map, 30.0) == 0);
    CHECK(neighboursOf(map, 40.0) == 4);
    CHECK(neighboursOf(map, 50.0) == 2);
    CHECK(neighboursOf(map, 60.0) == 4);
    CHECK(map.hasCloseNeighbor(Eigen::Vector3d(60.0, 0.0, 0.0), 0.05));
    CHECK(!map.hasCloseNeighbor(Eigen::Vector3d(10.0, 0.0, 0.0), 0.05));
}

void testOversizedScanThrows() {
    std::cout << "[2] A scan above the per-scan cap throws std::length_error..." << std::endl;
    MapManager map(3, 4);
    bool threw = false;
    try {
        map.addScan(lineScan(0.0, 5));
    } catch (const std::length_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(map.isEmpty());
}

} // namespace

int main() {
    testWindowEvictsOldestScans();
    testOversizedScanThrows();

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
