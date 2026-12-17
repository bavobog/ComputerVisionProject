#include "SmallObjectRemoval.h"

void removeSmallObjects(std::vector<Point3D>& point_cloud, const ScanKDTree& tree, double cluster_radius, SmallObjectRemovalBuffers& buffers) {
    std::vector<GroundDetectionData>& data = buffers.data;
    data.assign(point_cloud.size(), GroundDetectionData()); // reuses the previous scan's memory
    detectGround(point_cloud, data, tree, buffers.ground);
    clusterPoints(point_cloud, tree, cluster_radius, buffers);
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
    double radius_squared;
    size_t found = 0;

    double worstDist() const { return radius_squared; }
    bool full() const { return true; }
    size_t size() const { return found; }

    bool addPoint(double distance_squared, size_t idx) {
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
void clusterPoints(const std::vector<Point3D>& point_cloud, const ScanKDTree& tree, double radius, SmallObjectRemovalBuffers& buffers) {
    const std::vector<GroundDetectionData>& data = buffers.data;
    std::vector<std::atomic<size_t>>& parent = buffers.parent;

    const size_t n = point_cloud.size();

    if (parent.size() < n) {
        parent = std::vector<std::atomic<size_t>>(n); // atomics cannot be moved, so no resize
    }
    for (size_t i = 0; i < n; i++) {
        parent[i].store(i, std::memory_order_relaxed);
    }

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < n; i++) {
        if (data[i].isGround) {
            continue;
        }
        const double query[3] = {point_cloud[i].position.x(), point_cloud[i].position.y(), point_cloud[i].position.z()};
        ClusterLinker linker{data, parent, i, radius*radius};
        tree.radiusSearchCustomCallback(query, linker, nanoflann::SearchParameters(0, false));
    }

    // Number the clusters by their root, the smallest point
    std::vector<size_t>& cluster_of = buffers.cluster_of;
    cluster_of.resize(n);
    size_t num_clusters = 0;
    for (size_t i = 0; i < n; i++) {
        if (data[i].isGround) {
            continue;
        }
        const size_t root = findRoot(parent, i);
        cluster_of[i] = root == i ? num_clusters++ : cluster_of[root];
    }

    std::vector<std::vector<size_t>>& clusters = buffers.clusters;
    for (std::vector<size_t>& cluster : clusters) {
        cluster.clear(); // keeps its memory for the next scan
    }
    clusters.resize(num_clusters);
    for (size_t i = 0; i < n; i++) {
        if (!data[i].isGround) {
            clusters[cluster_of[i]].push_back(i);
        }
    }
}

void detectSmallObjects(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, const std::vector<std::vector<size_t>>& clusters) {

    for (const std::vector<size_t>& cluster : clusters) {

        size_t first_idx = cluster[0];

        double min_x = point_cloud[first_idx].position.x();
        double max_x = point_cloud[first_idx].position.x();

        double min_y = point_cloud[first_idx].position.y();
        double max_y = point_cloud[first_idx].position.y();

        double min_z = point_cloud[first_idx].position.z();
        double max_z = point_cloud[first_idx].position.z();

        for (size_t idx : cluster) {

            double x = point_cloud[idx].position.x();
            double y = point_cloud[idx].position.y();
            double z = point_cloud[idx].position.z();

            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;

            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;

            if (z < min_z) min_z = z;
            if (z > max_z) max_z = z;
        }

        double size_x = max_x - min_x;
        double size_y = max_y - min_y;
        double size_z = max_z - min_z;

        if (size_x < 14.0 && size_y < 14.0 && size_z < 4.0) {
            for (size_t idx : cluster) {
                data[idx].isSmallObject = true;
            }
        }
    }
}

void filterSmallObjects(std::vector<Point3D>& point_cloud, const std::vector<GroundDetectionData>& data) {

    size_t num_kept = 0; // points are kept in place, in order

    for (size_t i = 0; i < point_cloud.size(); i++) {

        if (!data[i].isSmallObject) {
            point_cloud[num_kept++] = point_cloud[i];
        }
    }

    point_cloud.resize(num_kept);
}
