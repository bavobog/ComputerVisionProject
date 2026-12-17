#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

// The map is the point positions of the last max_scans scans, kept in a voxel grid, so adding a
// scan only touches the cells of the points that enter or leave the window instead of rebuilding
// a search tree (paper, section VI-C).
class MapManager {
public:
    // Throws std::invalid_argument if max_scans is below 1.
    explicit MapManager(int max_scans);

    void addScan(const std::vector<Eigen::Vector3d>& scan_in_world);
    // True if a map point lies within r_max of query_pt (distance <= r_max), or the map is empty.
    bool hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const;
    // Calls visit(const Eigen::Vector3d&) on each map point within r of query_pt (distance < r),
    // without copying or allocating. The order depends only on the map's contents and the query.
    template <class Visitor>
    void forEachInRadius(const Eigen::Vector3d& query_pt, double r, Visitor&& visit) const;

    bool isEmpty() const { return cells_.empty(); }

private:
    // One cell's points, oldest first. Points before head have left the window.
    struct Cell {
        std::vector<Eigen::Vector3d> points;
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
    // half-side r around q, until f returns false.
    template <class F>
    void forEachCandidate(const Eigen::Vector3d& q, double r, F&& f) const;

    size_t max_scans_;
    std::deque<std::vector<uint64_t>> scan_cells_; // each window scan's cell key per point, oldest scan first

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
                for (size_t k = cell.head; k < cell.points.size(); ++k) {
                    const Eigen::Vector3d& p = cell.points[k];
                    if (!f((q - p).squaredNorm(), p)) return;
                }
            }
        }
    }
}

template <class Visitor>
void MapManager::forEachInRadius(const Eigen::Vector3d& query_pt, double r, Visitor&& visit) const {
    const double radius_sq = r * r;
    forEachCandidate(query_pt, r, [&](double d2, const Eigen::Vector3d& p) {
        if (d2 < radius_sq) visit(p);
        return true;
    });
}
