// MapManager keeps the last max_scans scans in a circular buffer. These checks drive the window
// through eviction and wrap-around and look at what the queries see.
#include "MapManager.h"
#include "check.h"

#include <algorithm>
#include <deque>
#include <iostream>
#include <random>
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

// Positions of the points in `scans` within r of q (d < r, or d <= r when `inclusive`), sorted.
std::vector<Eigen::Vector3d> bruteForce(const std::deque<std::vector<Point3D>>& scans,
                                        const Eigen::Vector3d& q, double r, bool inclusive) {
    std::vector<Eigen::Vector3d> found;
    for (const auto& scan : scans) {
        for (const Point3D& p : scan) {
            const double d2 = (q - p.position).squaredNorm();
            if (d2 < r * r || (inclusive && d2 == r * r)) found.push_back(p.position);
        }
    }
    return found;
}

bool lexLess(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::lexicographical_compare(a.data(), a.data() + 3, b.data(), b.data() + 3);
}

void testQueriesMatchBruteForce() {
    std::cout << "[3] Random scans through 40 evictions: queries equal brute force..." << std::endl;
    constexpr int kWindow = 5;
    MapManager map(kWindow, 400);
    std::deque<std::vector<Point3D>> window;
    std::mt19937 rng(7);

    for (int s = 0; s < kWindow + 40; ++s) {
        // Alternate dense scans, which pile many points into each cell, with sparse wide ones
        const double half = s % 2 == 0 ? 0.5 : 3.0;
        std::uniform_real_distribution<double> coord(-half, half);
        std::vector<Point3D> scan(std::uniform_int_distribution<size_t>(0, 400)(rng));
        for (Point3D& p : scan) p.position = Eigen::Vector3d(coord(rng), coord(rng), coord(rng));
        map.addScan(scan);
        window.push_back(scan);
        if (window.size() > kWindow) window.pop_front();

        std::uniform_real_distribution<double> query(-3.5, 3.5);
        for (int i = 0; i < 40; ++i) {
            const Eigen::Vector3d q(query(rng), query(rng), query(rng));
            for (const double r : {0.05, 0.2, 1.0}) {
                std::vector<Point3D> neighbors;
                map.queryRadius(q, r, neighbors);
                std::vector<Eigen::Vector3d> got;
                for (const Point3D& p : neighbors) got.push_back(p.position);
                std::vector<Eigen::Vector3d> want = bruteForce(window, q, r, false);
                std::sort(got.begin(), got.end(), lexLess);
                std::sort(want.begin(), want.end(), lexLess);
                CHECK(got == want);
                CHECK(map.hasCloseNeighbor(q, r) == !bruteForce(window, q, r, true).empty());
            }
        }
    }
}

void testRadiusBoundary() {
    std::cout << "[4] A point at exactly r: hasCloseNeighbor counts it, queryRadius does not..." << std::endl;
    MapManager map(2, 1);
    Point3D p;
    p.position = Eigen::Vector3d(0.25, 0.0, 0.0);
    map.addScan({p});
    std::vector<Point3D> neighbors;
    map.queryRadius(Eigen::Vector3d::Zero(), 0.25, neighbors);
    CHECK(neighbors.empty());
    CHECK(map.hasCloseNeighbor(Eigen::Vector3d::Zero(), 0.25));
    CHECK(!map.hasCloseNeighbor(Eigen::Vector3d::Zero(), 0.2499));
}

} // namespace

int main() {
    testWindowEvictsOldestScans();
    testOversizedScanThrows();
    testQueriesMatchBruteForce();
    testRadiusBoundary();

    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
