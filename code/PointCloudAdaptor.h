#pragma once

#include <cstddef>
#include "PointCloud.h"
#include <nanoflann.hpp>


class PointCloudAdaptor {
private:
    const PointCloud& cloud;

public:
    PointCloudAdaptor(const PointCloud& point_cloud);

    size_t kdtree_get_point_count() const;

    float kdtree_get_pt(size_t idx, size_t dim) const;

    template <class BBOX>
    bool kdtree_get_bbox(BBOX& bb) const {
        return false;
    }
};


using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<float, PointCloudAdaptor>, // L2 to use Euclidean distance
    PointCloudAdaptor,
    3, // Number of dimensions
    size_t
>;