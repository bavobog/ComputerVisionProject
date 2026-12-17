#include "MapManager.h"

#include <limits>
#include <stdexcept>

namespace {

size_t checkedScanCount(int max_scans) {
    if (max_scans < 1) throw std::invalid_argument("MapManager: max_scans must be at least 1");
    return static_cast<size_t>(max_scans);
}

size_t checkedCapacity(size_t max_scans, size_t max_points_per_scan) {
    if (max_points_per_scan > std::numeric_limits<uint32_t>::max() / max_scans) {
        throw std::invalid_argument("MapManager: the window must hold at most 2^32 points");
    }
    return max_scans * max_points_per_scan;
}

} // namespace

MapManager::MapManager(int max_scans, size_t max_points_per_scan)
    : max_scans_(checkedScanCount(max_scans)),
      max_points_per_scan_(max_points_per_scan),
      map_points_(checkedCapacity(max_scans_, max_points_per_scan)),
      scan_sizes_(max_scans_) {}

void MapManager::addScan(const std::vector<Point3D>& scan_in_world) {
    if (scan_in_world.size() > max_points_per_scan_) {
        throw std::length_error("MapManager::addScan: scan exceeds max_points_per_scan");
    }
    const size_t capacity = map_points_.size();

    // Evict the oldest scan once the window is full. Its points are the oldest of their cells.
    if (num_scans_ == max_scans_) {
        const size_t evicted = scan_sizes_[oldest_scan_];
        for (size_t k = 0; k < evicted; ++k) {
            size_t slot = tail_ + k;
            if (slot >= capacity) slot -= capacity;
            const auto it = cells_.find(cellKeyOf(map_points_[slot].position));
            Cell& cell = it->second;
            if (++cell.head == cell.slots.size()) {
                cells_.erase(it);
            } else if (cell.head >= 32 && 2 * cell.head >= cell.slots.size()) {
                // Drop the evicted slots once they are half the cell, so a cell holds at most
                // max(31, live) of them
                cell.slots.erase(cell.slots.begin(), cell.slots.begin() + cell.head);
                cell.head = 0;
            }
        }
        tail_ += evicted;
        if (tail_ >= capacity) tail_ -= capacity;
        count_ -= evicted;
        oldest_scan_ = (oldest_scan_ + 1) % max_scans_;
        --num_scans_;
    }

    // Copy the new scan in after the newest point, wrapping at the end of the buffer
    size_t head = tail_ + count_;
    if (head >= capacity) head -= capacity;
    for (const Point3D& p : scan_in_world) {
        map_points_[head] = p;
        cells_[cellKeyOf(p.position)].slots.push_back(static_cast<uint32_t>(head));
        if (++head == capacity) head = 0;
    }

    scan_sizes_[(oldest_scan_ + num_scans_) % max_scans_] = scan_in_world.size();
    ++num_scans_;
    count_ += scan_in_world.size();
}

bool MapManager::hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const {
    if (isEmpty()) return true;

    const double r_max_sq = r_max * r_max;
    bool found = false;
    forEachCandidate(query_pt, r_max, [&](double d2, const Point3D&) {
        found = d2 <= r_max_sq;
        return !found;
    });
    return found;
}

void MapManager::queryRadius(const Eigen::Vector3d& query_pt, double r,
                              std::vector<Point3D>& out_neighbors) const
{
    out_neighbors.clear();
    forEachInRadius(query_pt, r, [&out_neighbors](const Point3D& p) { out_neighbors.push_back(p); });
}
