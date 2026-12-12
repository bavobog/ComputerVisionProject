#include "SmallObjectRemoval.h"
#include <iostream>

SmallObjectWorkspace::SmallObjectWorkspace(size_t max_points) {
    data.reserve(max_points);
    ground.reserve(max_points);
    matches.reserve(16384); // radius-search results per point, at most about 6k on KITTI; grows if a search finds more
    visited.reserve(max_points);
    clusters.points.reserve(max_points);
    clusters.offsets.reserve(max_points + 1);
}

void removeSmallObjects(PointCloud& point_cloud, const KDTree& tree, SmallObjectWorkspace& workspace) {
    std::vector<GroundDetectionData>& data = workspace.data;
    data.assign(point_cloud.points.size(), GroundDetectionData());
    detectGround(point_cloud, data, tree, workspace.ground);
    clusterPoints(point_cloud, data, workspace.clusters, tree, workspace.matches, workspace.visited);
    detectSmallObjects(point_cloud, data, workspace.clusters);
    filterSmallObjects(point_cloud, data);
}

void clusterPoints(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, Clusters& clusters, const KDTree& tree, std::vector<nanoflann::ResultItem<size_t, float>>& matches, std::vector<bool>& visited) {

    visited.assign(point_cloud.points.size(), false);
    clusters.points.clear();
    clusters.offsets.assign(1, 0);
    const float radius = 0.75; // Paper recommended 0.5

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        if (data[i].isGround || visited[i]) {
            continue;
        }

        // The cluster's points double as the queue: points are appended in visiting order
        size_t queue_head = clusters.points.size();

        clusters.points.push_back(i);
        visited[i] = true; 

        while(queue_head < clusters.points.size()) {

            float query[3]; // Coordinates of point

            size_t current_idx = clusters.points[queue_head++];

            query[0] = point_cloud.points[current_idx].x;
            query[1] = point_cloud.points[current_idx].y;
            query[2] = point_cloud.points[current_idx].z;
            
            tree.radiusSearch(query, radius*radius, matches);

            for (size_t j = 0; j < matches.size(); j++) {

                size_t idx = matches[j].first;
                if(data[idx].isGround || visited[idx]) {
                    continue;
                }
                
                visited[idx] = true;
                clusters.points.push_back(idx);
            }
        } 
        clusters.offsets.push_back(clusters.points.size());
    }
}

void detectSmallObjects(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const Clusters& clusters) {

    for (size_t c = 0; c < clusters.size(); c++) {

        const size_t cluster_begin = clusters.offsets[c];
        const size_t cluster_end = clusters.offsets[c + 1];

        size_t first_idx = clusters.points[cluster_begin];

        float min_x = point_cloud.points[first_idx].x;
        float max_x = point_cloud.points[first_idx].x;

        float min_y = point_cloud.points[first_idx].y;
        float max_y = point_cloud.points[first_idx].y;

        float min_z = point_cloud.points[first_idx].z;
        float max_z = point_cloud.points[first_idx].z;

        for (size_t k = cluster_begin; k < cluster_end; k++) {

            size_t idx = clusters.points[k];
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
            for (size_t k = cluster_begin; k < cluster_end; k++) {
                data[clusters.points[k]].isSmallObject = true;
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

    // Compact in place, keeping the point order
    size_t kept = 0;

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        if (!data[i].isSmallObject) {
            point_cloud.points[kept++] = point_cloud.points[i];
        }
    }

    point_cloud.points.resize(kept);
}
