#include "SmallObjectRemoval.h"
#include <iostream>

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectRemovalBuffers& buffers) {
    std::vector<GroundDetectionData>& data = buffers.data;
    data.assign(point_cloud.points.size(), GroundDetectionData()); // reuses the previous scan's memory
    detectGround(point_cloud, data, tree, buffers.ground);
    clusterPoints(point_cloud, data, buffers.clusters, tree);
    detectSmallObjects(point_cloud, data, buffers.clusters);
    filterSmallObjects(point_cloud, data);
}

// Root of x in the union-find forest, halving the path on the way. parent[x] <= x always holds,
// so a root is the smallest index of its cluster.
static size_t findRoot(std::vector<std::atomic<size_t>>& parent, size_t x) {
    for (size_t p; (p = parent[x].load(std::memory_order_relaxed)) != x; x = p) {
        parent[x].store(parent[p].load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    return x;
}

// nanoflann result set for the radius search around point i: rather than storing the points it
// finds, it joins the cluster of each non-ground one with a larger index to the cluster of i
struct ClusterLinker {
    const std::vector<GroundDetectionData>& data;
    std::vector<std::atomic<size_t>>& parent;
    size_t i;
    float radius_squared;
    size_t found = 0;

    float worstDist() const { return radius_squared; }
    bool full() const { return true; }
    size_t size() const { return found; }

    bool addPoint(float distance_squared, size_t idx) {
        found++;
        if (distance_squared >= radius_squared || idx <= i || data[idx].isGround) {
            return true; // each pair once
        }
        // Link the larger root under the smaller; retry if another thread moved it first
        size_t a = i;
        size_t b = idx;
        while ((a = findRoot(parent, a)) != (b = findRoot(parent, b))) {
            if (a < b) std::swap(a, b);
            size_t expected = a;
            if (parent[a].compare_exchange_strong(expected, b)) break;
        }
        return true;
    }
};

// Clusters are the connected components of non-ground points closer than radius to each other,
// found with a concurrent union-find over parallel radius searches. They come out in the order a
// serial BFS from the lowest unvisited point finds them, each with its points in increasing order.
void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, Clusters& clusters, const KDTree& tree) {

    const size_t n = point_cloud.points.size();
    const float radius = 0.75; // Paper recommended 0.5

    if (clusters.parent.size() < n) {
        clusters.parent = std::vector<std::atomic<size_t>>(n); // atomics cannot be moved, so no resize
    }
    for (size_t i = 0; i < n; i++) {
        clusters.parent[i].store(i, std::memory_order_relaxed);
    }

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < n; i++) {
        if (data[i].isGround) {
            continue;
        }
        const float query[3] = {point_cloud.points[i].x, point_cloud.points[i].y, point_cloud.points[i].z};
        ClusterLinker linker{data, clusters.parent, i, radius*radius};
        tree.radiusSearchCustomCallback(query, linker, nanoflann::SearchParameters(0, false));
    }

    // Number the clusters by their root, the smallest point, then lay their points out flat
    std::vector<size_t>& cluster_of = clusters.cluster_of;
    cluster_of.resize(n);
    size_t num_clusters = 0;
    for (size_t i = 0; i < n; i++) {
        if (data[i].isGround) {
            continue;
        }
        const size_t root = findRoot(clusters.parent, i);
        cluster_of[i] = root == i ? num_clusters++ : cluster_of[root];
    }

    std::vector<size_t>& offsets = clusters.offsets;
    offsets.assign(num_clusters + 2, 0);
    for (size_t i = 0; i < n; i++) {
        if (!data[i].isGround) {
            offsets[cluster_of[i] + 2]++;
        }
    }
    for (size_t c = 2; c < offsets.size(); c++) {
        offsets[c] += offsets[c - 1]; // offsets[c + 1] is where cluster c starts
    }
    clusters.points.resize(offsets.back());
    for (size_t i = 0; i < n; i++) {
        if (!data[i].isGround) {
            clusters.points[offsets[cluster_of[i] + 1]++] = i; // offsets[c + 1] ends as where cluster c ends
        }
    }
    offsets.pop_back();
}

void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const Clusters& clusters) {

    for (size_t c = 0; c < clusters.size(); c++) {
        Clusters::Range cluster = clusters[c];

        size_t first_idx = cluster[0];

        float min_x = point_cloud.points[first_idx].x;
        float max_x = point_cloud.points[first_idx].x;

        float min_y = point_cloud.points[first_idx].y;
        float max_y = point_cloud.points[first_idx].y;

        float min_z = point_cloud.points[first_idx].z;
        float max_z = point_cloud.points[first_idx].z;

        for (size_t idx : cluster) {

            float x = point_cloud.points[idx].x;
            float y = point_cloud.points[idx].y;
            float z = point_cloud.points[idx].z;

            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;

            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;

            if (z < min_z) min_z = z;
            if (z > max_z) max_z = z;
        }

        float size_x = max_x - min_x;
        float size_y = max_y - min_y;
        float size_z = max_z - min_z;

        if (size_x < 14.0f && size_y < 14.0f && size_z < 4.0f) {
            for (size_t idx : cluster) {
                data[idx].isSmallObject = true;
            }
        }
    }

    size_t removed_points = 0;

    for (size_t i = 0; i < data.size(); i++) {
        if (data[i].isSmallObject) {
            removed_points++;
        }
    }
    std::cout << "Number of clusters: " << clusters.size() << std::endl;
    std::cout << "Removed points: " << removed_points << std::endl;
    std::cout << "Removed percentage: " << 100.0f * removed_points / data.size() << "%" << std::endl;
}

void filterSmallObjects(PointCloud& point_cloud, const std::vector<GroundDetectionData>& data) {

    std::vector<tPoint> filtered_points; 
    filtered_points.reserve(point_cloud.points.size());

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        if (!data[i].isSmallObject) {
            filtered_points.push_back(point_cloud.points[i]);
        }
    }

    point_cloud.points = std::move(filtered_points);
}
