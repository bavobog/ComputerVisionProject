#pragma once
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "GroundDetection.h"

// Clusters stored flat: cluster c is points[offsets[c]] .. points[offsets[c + 1] - 1]
struct Clusters {
    std::vector<size_t> points;
    std::vector<size_t> offsets;

    size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }
};

// Buffers removeSmallObjects reuses from scan to scan, sized once for max_points
struct SmallObjectWorkspace {
    explicit SmallObjectWorkspace(size_t max_points);

    std::vector<GroundDetectionData> data;
    GroundDetectionWorkspace ground;
    std::vector<nanoflann::ResultItem<size_t, float>> matches;
    std::vector<bool> visited;
    Clusters clusters;
};

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectWorkspace& workspace);
void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, Clusters& clusters, const KDTree& tree, std::vector<nanoflann::ResultItem<size_t, float>>& matches, std::vector<bool>& visited);
void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const Clusters& clusters);
void filterSmallObjects(PointCloud& point_cloud, const std::vector<GroundDetectionData>& data);
