#pragma once

#include "nanoflann.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <vector>

struct Point3D {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double a2d = 0.0; // Planarity factor
};

// KD-tree over a scan's positions, for ground detection, small-object clustering and normals
struct ScanPointCloudAdaptor {
    const std::vector<Point3D>& pts;

    [[nodiscard]] inline size_t kdtree_get_point_count() const { return pts.size(); }

    [[nodiscard]] inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return pts[idx].position[dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

using ScanKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, ScanPointCloudAdaptor>,
    ScanPointCloudAdaptor, 3, uint32_t>;
