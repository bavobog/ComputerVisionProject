#include "MapManager.h"

#include <stdexcept>

MapManager::MapManager(int max_scans) : max_scans_(static_cast<size_t>(max_scans)) {
    if (max_scans < 1) throw std::invalid_argument("MapManager: max_scans must be at least 1");
}

void MapManager::addScan(const std::vector<Eigen::Vector3d>& scan_in_world) {
    // Evict the oldest scan once the window is full. Its points are the oldest of their cells.
    if (scan_cells_.size() == max_scans_) {
        for (const uint64_t key : scan_cells_.front()) {
            const auto it = cells_.find(key);
            Cell& cell = it->second;
            if (++cell.head == cell.points.size()) {
                cells_.erase(it);
            } else if (cell.head >= 32 && 2 * cell.head >= cell.points.size()) {
                // Drop the evicted points once they are half the cell, so a cell holds at most
                // max(31, live) of them
                cell.points.erase(cell.points.begin(), cell.points.begin() + cell.head);
                cell.head = 0;
            }
        }
        scan_cells_.pop_front();
    }

    std::vector<uint64_t>& keys = scan_cells_.emplace_back();
    keys.reserve(scan_in_world.size());
    for (const Eigen::Vector3d& p : scan_in_world) {
        keys.push_back(cellKeyOf(p));
        cells_[keys.back()].points.push_back(p);
    }
}

bool MapManager::hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const {
    if (isEmpty()) return true;

    const double r_max_sq = r_max * r_max;
    bool found = false;
    forEachCandidate(query_pt, r_max, [&](double d2, const Eigen::Vector3d&) {
        found = d2 <= r_max_sq;
        return !found;
    });
    return found;
}
