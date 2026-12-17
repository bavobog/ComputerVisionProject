#include "SmallObjectRemoval.h"
#include <queue>
#include <iostream>

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectRemovalBuffers& buffers) {
    std::vector<GroundDetectionData>& data = buffers.data;
    data.assign(point_cloud.points.size(), GroundDetectionData()); // reuses the previous scan's memory
    detectGround(point_cloud, data, tree, buffers.ground);
    std::vector<std::vector<size_t>> clusters;
    clusterPoints(point_cloud, data, clusters, tree);
    detectSmallObjects(point_cloud, data, clusters);
    filterSmallObjects(point_cloud, data);
}

void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, std::vector<std::vector<size_t>>& clusters, const KDTree& tree) {

    std::vector<bool> visited(point_cloud.points.size(), false);
    const float radius = 0.75; // Paper recommended 0.5

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        if (data[i].isGround || visited[i]) {
            continue;
        }

        std::vector<size_t> cluster;

        std::queue<size_t> point_queue;

        point_queue.push(i);
        visited[i] = true; 

        while(!point_queue.empty()) {

            float query[3]; // Coordinates of point
            std::vector<nanoflann::ResultItem<size_t, float>> matches;

            size_t current_idx = point_queue.front();
            point_queue.pop();
            cluster.push_back(current_idx);

            query[0] = point_cloud.points[current_idx].x;
            query[1] = point_cloud.points[current_idx].y;
            query[2] = point_cloud.points[current_idx].z;
            
            tree.radiusSearch(query, radius*radius, matches, nanoflann::SearchParameters(0, false)); // BFS needs no distance order

            for (size_t j = 0; j < matches.size(); j++) {

                size_t idx = matches[j].first;
                if(data[idx].isGround || visited[idx]) {
                    continue;
                }
                
                visited[idx] = true;
                point_queue.push(idx);
            }
        } 
        clusters.push_back(cluster);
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
