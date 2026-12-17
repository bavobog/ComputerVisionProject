#pragma once
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "GroundDetection.h"

// Buffers removeSmallObjects keeps from scan to scan, so that it allocates only while they grow
struct SmallObjectRemovalBuffers {
    std::vector<GroundDetectionData> data;
    GroundDetectionBuffers ground;
};

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectRemovalBuffers& buffers);
void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, std::vector<std::vector<size_t>>& clusters, const KDTree& tree);
void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const std::vector<std::vector<size_t>>& clusters);
void filterSmallObjects(PointCloud& point_cloud, const std::vector<GroundDetectionData>& data);
