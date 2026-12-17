#pragma once

#include "FeatureExtractor.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

// The map is the last max_scans scans. Points live in a circular buffer, and a voxel grid over
// that buffer answers the queries, so adding a scan only touches the cells of the points that
// enter or leave the window instead of rebuilding a search tree (paper, section VI-C).
class MapManager {
public:
    // Allocates the whole window up front: max_scans * max_points_per_scan points.
    // Throws std::invalid_argument if max_scans is below 1 or the window exceeds 2^32 points.
    explicit MapManager(int max_scans = 100, size_t max_points_per_scan = 130000);

    // Throws std::length_error if the scan has more than max_points_per_scan points.
    void addScan(const std::vector<Point3D>& scan_in_world);
    // True if a map point lies within r_max of query_pt (distance <= r_max), or the map is empty.
    bool hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const;
    // Fills out_neighbors with the map points within r of query_pt, in no particular order.
    void queryRadius(const Eigen::Vector3d& query_pt, double r,
                     std::vector<Point3D>& out_neighbors) const;
    // Calls visit(const Point3D&) on each map point within r of query_pt (distance < r), in
    // queryRadius's order, without copying or allocating. The order depends only on the map's
    // contents and the query.
    template <class Visitor>
    void forEachInRadius(const Eigen::Vector3d& query_pt, double r, Visitor&& visit) const;

    size_t totalPoints() const { return count_; }
    bool isEmpty() const { return count_ == 0; }

private:
    // Ring slots of one cell's points, oldest first. Slots before head have left the window.
    struct Cell {
        std::vector<uint32_t> slots;
        uint32_t head = 0;
    };
    struct KeyHash {
        size_t operator()(uint64_t k) const {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            return k;
        }
    };

    static constexpr double kCellSize = 0.2; // m, the matcher's and the outlier test's radius

    static int64_t cellCoord(double v) { return static_cast<int64_t>(std::floor(v / kCellSize)); }
    // 21 bits per axis covers +-200 km. Farther cells share keys, which only adds candidates
    // that the distance test then rejects.
    static uint64_t cellKey(int64_t x, int64_t y, int64_t z) {
        constexpr int64_t kOffset = int64_t{1} << 20;
        constexpr uint64_t kMask = (uint64_t{1} << 21) - 1;
        return ((static_cast<uint64_t>(x + kOffset) & kMask) << 42) |
               ((static_cast<uint64_t>(y + kOffset) & kMask) << 21) |
               (static_cast<uint64_t>(z + kOffset) & kMask);
    }
    static uint64_t cellKeyOf(const Eigen::Vector3d& p) {
        return cellKey(cellCoord(p.x()), cellCoord(p.y()), cellCoord(p.z()));
    }

    // Calls f(squared distance, point) on every point of the cells that overlap the cube of
    // half-side r around q, until f returns false. The squared distance is nanoflann's L2.
    template <class F>
    void forEachCandidate(const Eigen::Vector3d& q, double r, F&& f) const;

    size_t max_scans_;
    size_t max_points_per_scan_;
    std::vector<Point3D> map_points_;   // circular buffer, oldest scan first from tail_
    std::vector<size_t> scan_sizes_;    // circular buffer of the window's scan sizes
    size_t oldest_scan_ = 0;
    size_t num_scans_ = 0;
    size_t tail_ = 0;                   // ring slot of the oldest point
    size_t count_ = 0;

    std::unordered_map<uint64_t, Cell, KeyHash> cells_;
};

template <class F>
void MapManager::forEachCandidate(const Eigen::Vector3d& q, double r, F&& f) const {
    // The 1 um pad keeps a point at distance r in range when q +- r rounds past a cell boundary
    const double reach = r + 1e-6;
    const int64_t x0 = cellCoord(q.x() - reach), x1 = cellCoord(q.x() + reach);
    const int64_t y0 = cellCoord(q.y() - reach), y1 = cellCoord(q.y() + reach);
    const int64_t z0 = cellCoord(q.z() - reach), z1 = cellCoord(q.z() + reach);
    for (int64_t x = x0; x <= x1; ++x) {
        for (int64_t y = y0; y <= y1; ++y) {
            for (int64_t z = z0; z <= z1; ++z) {
                const auto it = cells_.find(cellKey(x, y, z));
                if (it == cells_.end()) continue;
                const Cell& cell = it->second;
                for (size_t k = cell.head; k < cell.slots.size(); ++k) {
                    const Point3D& p = map_points_[cell.slots[k]];
                    const double dx = q.x() - p.position.x();
                    const double dy = q.y() - p.position.y();
                    const double dz = q.z() - p.position.z();
                    double d2 = 0.0;
                    d2 += dx * dx;
                    d2 += dy * dy;
                    d2 += dz * dz;
                    if (!f(d2, p)) return;
                }
            }
        }
    }
}

template <class Visitor>
void MapManager::forEachInRadius(const Eigen::Vector3d& query_pt, double r, Visitor&& visit) const {
    const double radius_sq = r * r;
    forEachCandidate(query_pt, r, [&](double d2, const Point3D& p) {
        if (d2 < radius_sq) visit(p);
        return true;
    });
}
