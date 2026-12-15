#pragma once

#include "FeatureExtractor.h"
#include "nanoflann.hpp"

#include <Eigen/Dense>
#include <memory>
#include <vector>

// Dense view of the map's circular point buffer: index i is the i-th oldest map point
struct MapPointCloudAdaptor {
    const Point3D* ring = nullptr;
    size_t capacity = 0;
    size_t tail = 0;   // ring slot of the oldest point
    size_t count = 0;

    inline const Point3D& point(const size_t idx) const {
        size_t slot = tail + idx;
        if (slot >= capacity) slot -= capacity;
        return ring[slot];
    }

    inline size_t kdtree_get_point_count() const { return count; }

    inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return point(idx).position[dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

using MapKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, MapPointCloudAdaptor>,
    MapPointCloudAdaptor, 3, size_t>;

class MapManager {
public:
    // Allocates the whole window up front: max_scans * max_points_per_scan points.
    // Throws std::invalid_argument if max_scans is below 1.
    explicit MapManager(int max_scans = 100, size_t max_points_per_scan = 130000);

    // Throws std::length_error if the scan has more than max_points_per_scan points.
    void addScan(const std::vector<Point3D>& scan_in_world);
    bool hasCloseNeighbor(const Eigen::Vector3d& query_pt, double r_max) const;
    void queryRadius(const Eigen::Vector3d& query_pt, double r,
                     std::vector<Point3D>& out_neighbors) const;

    size_t totalPoints() const { return adaptor_->count; }
    bool isEmpty() const { return adaptor_->count == 0; }

private:
    size_t max_scans_;
    size_t max_points_per_scan_;
    std::vector<Point3D> map_points_;   // circular buffer, oldest scan first from adaptor_->tail
    std::vector<size_t> scan_sizes_;    // circular buffer of the window's scan sizes
    size_t oldest_scan_ = 0;
    size_t num_scans_ = 0;

    std::unique_ptr<MapPointCloudAdaptor> adaptor_;
    std::unique_ptr<MapKDTree> kd_tree_;
};
