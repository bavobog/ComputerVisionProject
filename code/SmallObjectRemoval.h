#pragma once
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "GroundDetection.h"
#include <atomic>

// The clusters stored flat: cluster c is points[offsets[c]] .. points[offsets[c + 1] - 1], in
// increasing point order. parent and cluster_of are clusterPoints' scratch.
struct Clusters {
    std::vector<size_t> points;
    std::vector<size_t> offsets;
    std::vector<std::atomic<size_t>> parent; // union-find forest over the scan's points
    std::vector<size_t> cluster_of;

    struct Range {
        const size_t* first;
        const size_t* last;
        const size_t* begin() const { return first; }
        const size_t* end() const { return last; }
        size_t operator[](size_t k) const { return first[k]; }
    };

    size_t size() const { return offsets.size() - 1; }
    Range operator[](size_t c) const { return {points.data() + offsets[c], points.data() + offsets[c + 1]}; }
};

// Buffers removeSmallObjects keeps from scan to scan, so that it allocates only while they grow
struct SmallObjectRemovalBuffers {
    std::vector<GroundDetectionData> data;
    GroundDetectionBuffers ground;
    Clusters clusters;
};

// cluster_radius: non-ground points closer than this to each other (in m) share a cluster
void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, float cluster_radius, SmallObjectRemovalBuffers& buffers);
void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, Clusters& clusters, const KDTree& tree, float radius);
void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const Clusters& clusters);
void filterSmallObjects(PointCloud& point_cloud, const std::vector<GroundDetectionData>& data);
