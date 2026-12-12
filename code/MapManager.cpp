#include "MapManager.h" // or "MapManager.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

MapManager::MapManager(int max_scans, size_t max_points_per_scan)
    : max_scans_(max_scans),
      max_points_per_scan_(max_points_per_scan),
      map_points_(static_cast<size_t>(max_scans) * max_points_per_scan),
      scan_sizes_(max_scans),
      adaptor_(std::make_unique<MapPointCloudAdaptor>()),
      kd_tree_(std::make_unique<MapKDTree>(
          3, *adaptor_,
          nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex)))
{
    if (max_scans < 1) throw std::invalid_argument("MapManager: max_scans must be at least 1");
    adaptor_->ring = map_points_.data();
    adaptor_->capacity = map_points_.size();
    kd_tree_->vAcc_.reserve(map_points_.size());
    kd_tree_->pool_.reserve(map_points_.size() * 24); // its nodes take at most 18 bytes per point on KITTI
}

void MapManager::addScan(const std::vector<Point3D>& scan_in_world) {
    if (scan_in_world.size() > max_points_per_scan_) {
        throw std::length_error("MapManager::addScan: scan exceeds max_points_per_scan");
    }

    // Evict the oldest scan once the window is full
    if (num_scans_ == max_scans_) {
        const size_t evicted = scan_sizes_[oldest_scan_];
        adaptor_->tail += evicted;
        if (adaptor_->tail >= adaptor_->capacity) adaptor_->tail -= adaptor_->capacity;
        adaptor_->count -= evicted;
        oldest_scan_ = (oldest_scan_ + 1) % max_scans_;
        --num_scans_;
    }

    // Copy the new scan in after the newest point, wrapping at the end of the buffer
    size_t head = adaptor_->tail + adaptor_->count;
    if (head >= adaptor_->capacity) head -= adaptor_->capacity;
    const size_t first_part = std::min(scan_in_world.size(), adaptor_->capacity - head);
    std::copy(scan_in_world.begin(), scan_in_world.begin() + first_part, map_points_.begin() + head);
    std::copy(scan_in_world.begin() + first_part, scan_in_world.end(), map_points_.begin());

    scan_sizes_[(oldest_scan_ + num_scans_) % max_scans_] = scan_in_world.size();
    ++num_scans_;
    adaptor_->count += scan_in_world.size();

    kd_tree_->buildIndex();
}

bool MapManager::hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const {
    if (isEmpty()) return true;

    size_t out_idx;
    double out_dist_sq;
    nanoflann::KNNResultSet<double, size_t> resultSet(1);
    resultSet.init(&out_idx, &out_dist_sq);

    kd_tree_->findNeighbors(resultSet, query_pt.data());

    return (std::sqrt(out_dist_sq) <= r_max);
}

void MapManager::queryRadius(const Eigen::Vector3d& query_pt, double r,
                              std::vector<Point3D>& out_neighbors) const
{
    MapRadiusResults indices_dists;
    queryRadius(query_pt, r, out_neighbors, indices_dists);
}

void MapManager::queryRadius(const Eigen::Vector3d& query_pt, double r,
                              std::vector<Point3D>& out_neighbors, MapRadiusResults& indices_dists) const
{
    out_neighbors.clear();
    if (isEmpty()) return;

    nanoflann::SearchParameters params;
    params.sorted = false;

    const double radius_sq = r * r;
    kd_tree_->radiusSearch(query_pt.data(), radius_sq, indices_dists, params);

    out_neighbors.reserve(indices_dists.size());
    for (const auto& item : indices_dists) {
        out_neighbors.push_back(adaptor_->point(item.first));
    }
}
