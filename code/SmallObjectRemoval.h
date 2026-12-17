#pragma once
#include "Point3D.h"
#include "GroundDetection.h"
#include <atomic>

// Buffers removeSmallObjects keeps from scan to scan, so that it allocates only while they grow.
// clusters holds the point indices of each cluster in increasing order; parent and cluster_of are
// clusterPoints' scratch.
struct SmallObjectRemovalBuffers {
    std::vector<GroundDetectionData> data;
    GroundDetectionBuffers ground;
    std::vector<std::vector<size_t>> clusters;
    std::vector<std::atomic<size_t>> parent; // union-find forest over the scan's points
    std::vector<size_t> cluster_of;
};

// cluster_radius: non-ground points closer than this to each other (in m) share a cluster
void removeSmallObjects(std::vector<Point3D>& point_cloud, const ScanKDTree& tree, double cluster_radius, SmallObjectRemovalBuffers& buffers);
void clusterPoints(const std::vector<Point3D>& point_cloud, const ScanKDTree& tree, double radius, SmallObjectRemovalBuffers& buffers);
void detectSmallObjects(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, const std::vector<std::vector<size_t>>& clusters);
void filterSmallObjects(std::vector<Point3D>& point_cloud, const std::vector<GroundDetectionData>& data);
