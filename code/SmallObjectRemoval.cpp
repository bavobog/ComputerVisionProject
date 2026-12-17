#include "SmallObjectRemoval.h"
#include <atomic>
#include <iostream>

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree) {
    std::vector<GroundDetectionData> data(point_cloud.points.size()); 
    detectGround(point_cloud, data, tree);
    std::vector<std::vector<size_t>> clusters;
    clusterPoints(point_cloud, data, clusters, tree);
    detectSmallObjects(point_cloud, data, clusters);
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

// Clusters are the connected components of non-ground points within `radius`, found with a
// concurrent union-find. They come out in the order a serial BFS from the lowest unvisited
// index finds them; only the order of points inside a cluster differs.
void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, std::vector<std::vector<size_t>>& clusters, const KDTree& tree) {

    const size_t n = point_cloud.points.size();
    std::vector<std::atomic<size_t>> parent(n);
    for (size_t i = 0; i < n; i++) {
        parent[i].store(i, std::memory_order_relaxed);
    }
    const float radius = 0.75; // Paper recommended 0.5

    #pragma omp parallel
    {
        std::vector<nanoflann::ResultItem<size_t, float>> matches;

        #pragma omp for schedule(dynamic, 256)
        for (size_t i = 0; i < n; i++) {
            if (data[i].isGround) {
                continue;
            }

            const float query[3] = {point_cloud.points[i].x, point_cloud.points[i].y, point_cloud.points[i].z};
            tree.radiusSearch(query, radius*radius, matches, nanoflann::SearchParameters(0, false));

            for (const auto& match : matches) {
                size_t a = i;
                size_t b = match.first;
                if (b <= a || data[b].isGround) {
                    continue; // each pair once
                }
                // Link the larger root under the smaller; retry if another thread moved it first
                while ((a = findRoot(parent, a)) != (b = findRoot(parent, b))) {
                    if (a < b) std::swap(a, b);
                    size_t expected = a;
                    if (parent[a].compare_exchange_strong(expected, b)) break;
                }
            }
        }
    }

    std::vector<size_t> slot(n); // cluster index of each root
    for (size_t i = 0; i < n; i++) {
        if (data[i].isGround) {
            continue;
        }
        const size_t root = findRoot(parent, i);
        if (root == i) {
            slot[i] = clusters.size();
            clusters.emplace_back();
        }
        clusters[slot[root]].push_back(i);
    }
}

void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const std::vector<std::vector<size_t>>& clusters) {

    for (const std::vector<size_t>& cluster : clusters) {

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
