#include "PointCloudAdaptor.h"

PointCloudAdaptor::PointCloudAdaptor(const PointCloud& point_cloud)
    : cloud(point_cloud)
{
}

size_t PointCloudAdaptor::kdtree_get_point_count() const {
    return cloud.points.size();
}

float PointCloudAdaptor::kdtree_get_pt(size_t idx, size_t dim) const {
    if (dim == 0) {
        return cloud.points[idx].x;
    }

    if (dim == 1) {
        return cloud.points[idx].y;
    }

    return cloud.points[idx].z;
}