#include "GroundDetection.h"
#include <iostream>
#include <cmath>
#include <queue>
#include <set>
#include <stdexcept>
#include <fstream>



void findNeighbours(const PointCloud& point_cloud,  std::vector<GroundDetectionData>& data, const KDTree& tree) {

    size_t indices[N_NEIGHBOURS+1]; // output array for neighbour indices 51 because point itself also included in search
    float distances[N_NEIGHBOURS+1]; // output array for distances
    float query[3]; // Coordinates of point

    #pragma omp parallel for private(indices, distances, query)
    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        query[0] = point_cloud.points[i].x;
        query[1] = point_cloud.points[i].y;
        query[2] = point_cloud.points[i].z;

        size_t found = tree.knnSearch(query, N_NEIGHBOURS+1, indices, distances);
        if (found < N_NEIGHBOURS + 1) {
            throw std::runtime_error("Not enough neighbours found");
        }
        const float pi = 3.14159265;

        for (size_t j = 0; j < N_NEIGHBOURS; j++) {
               data[i].neighbours[j] = indices[j+1]; 
               data[i].distances[j] = distances[j+1]; 
        }
        data[i].density = N_NEIGHBOURS / (pi*data[i].distances[N_NEIGHBOURS-1]); 
    }
}

void computeNormals(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data,  size_t idx_point, bool filter) {
    float weights[N_NEIGHBOURS];
    float sum_weights = 0;
    Eigen::Vector3f barycenter = Eigen::Vector3f::Zero();
    bool accepted[N_NEIGHBOURS];
    size_t idx_neighbour;
    const float pi = 3.14159265;
    
    for (int i = 0; i < N_NEIGHBOURS; i++) {
        if (filter) {
            idx_neighbour = data[idx_point].neighbours[i];
            accepted[i] = std::abs(data[idx_point].normal.dot(data[idx_neighbour].normal)) > std::cos(30*pi/180); // Must be in radians   
        }

        else {
            accepted[i] = true;    
        }
    }

    for (int i = 0; i < N_NEIGHBOURS; i++) {

        if (!accepted[i]) {
            continue;
        }

        weights[i] =  std::exp(-2*(data[idx_point].distances[i]/data[idx_point].distances[N_NEIGHBOURS-1]));

        idx_neighbour = data[idx_point].neighbours[i];
        Eigen::Vector3f p(point_cloud.points[idx_neighbour].x, point_cloud.points[idx_neighbour].y, point_cloud.points[idx_neighbour].z);
        
        sum_weights += weights[i];
        barycenter += weights[i]*p;
    }

    barycenter = barycenter / sum_weights;
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();

    for (int i = 0; i < N_NEIGHBOURS; i++) {
        if (!accepted[i]) {
            continue;
        }
        idx_neighbour = data[idx_point].neighbours[i];
        Eigen::Vector3f p(point_cloud.points[idx_neighbour].x, point_cloud.points[idx_neighbour].y, point_cloud.points[idx_neighbour].z); 
        Eigen::Vector3f diff = p - barycenter;

        covariance += weights[i] * diff * diff.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance); // C is real and symm so can use selfadjoint solver which is faster

    if (filter) {
        data[idx_point].filtered_normal = solver.eigenvectors().col(0);
        data[idx_point].d = -data[idx_point].filtered_normal.dot(barycenter);
    }

    else {
        data[idx_point].normal = solver.eigenvectors().col(0);
    }
}

void computeLocalPlanarity(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point) {
    const float gamma = 0.05;
    size_t idx_neighbour;
    std::vector<size_t> accepted_neighbours;
    const float pi = 3.14159265;
    
    for (int i = 0; i < N_NEIGHBOURS; i++) {
        idx_neighbour = data[idx_point].neighbours[i];
        if (std::abs(data[idx_point].filtered_normal.dot(data[idx_neighbour].filtered_normal)) > std::cos(30*pi/180)) {
            accepted_neighbours.push_back(idx_neighbour);
        } 
    }

    if (accepted_neighbours.size() < 3) {
        data[idx_point].planarity_score = 0;
        return;
    }

    fitPlane(point_cloud, accepted_neighbours, data[idx_point].plane_normal, data[idx_point].d);

    int count = 0;

    for (size_t i : accepted_neighbours) {
        Eigen::Vector3f p(point_cloud.points[i].x, point_cloud.points[i].y, point_cloud.points[i].z); 
        float distance = std::abs(data[idx_point].plane_normal.dot(p) + data[idx_point].d);
        if (distance < gamma) {
            count++;
        }
    }
    data[idx_point].planarity_score = count / data[idx_point].density;
}

void voxelDecomposition(const PointCloud& point_cloud, std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size) {
    for (size_t i = 0; i < point_cloud.points.size(); i++) {

            VoxelCoordinates v;

            v.x = std::floor(point_cloud.points[i].x / voxel_size);
            v.y = std::floor(point_cloud.points[i].y / voxel_size);
            v.z = std::floor(point_cloud.points[i].z / voxel_size);

            voxels[v].push_back(i);
    }
}

void fitPlane(const PointCloud& point_cloud, const std::vector<size_t>& idx_points, Eigen::Vector3f& plane_normal, float& d) {

    if (idx_points.size() < 3) {
        return;
    }

    Eigen::Vector3f barycenter = Eigen::Vector3f::Zero();

    for (size_t idx : idx_points) {

        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

        barycenter += p;
    }

    barycenter /= idx_points.size();

    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();

    for (size_t idx : idx_points) {

        Eigen::Vector3f p(point_cloud.points[idx].x,
                          point_cloud.points[idx].y,
                          point_cloud.points[idx].z);

        Eigen::Vector3f diff = p - barycenter;

        covariance += diff * diff.transpose();
    }

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);

    if (solver.info() != Eigen::Success) {
        return;
    }

    plane_normal = solver.eigenvectors().col(0);
    d = -plane_normal.dot(barycenter);
}

size_t seedSelection(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data, const std::vector<bool>& attempted_seeds, float max_radius) {

    const float min_vertical_component = 0.98f;
    const float min_height = -3.0f;
    const float max_height = -1.3f;

    float best_score = 0.0f;
    size_t idx_seed = point_cloud.points.size();

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        if (data[i].isGround || attempted_seeds[i]) { 
            continue;
        }

        if (std::abs(data[i].plane_normal.z()) < min_vertical_component) {
            continue;
        }

        float x = point_cloud.points[i].x;
        float y = point_cloud.points[i].y;
        float z = point_cloud.points[i].z;

        if (x*x + y*y > max_radius*max_radius) {
            continue;
        }

        if (z < min_height || z > max_height) {
            continue;
        }

        Eigen::Vector3f p(x, y, z);

        float distance = std::abs(data[i].plane_normal.dot(p) + data[i].d);

        if (distance > 0.05f) { // Might be unnecesary
            continue;
        }

        if (data[i].planarity_score > best_score) {
            best_score = data[i].planarity_score;
            idx_seed = i;
        }
    }

    return idx_seed;
}

size_t growGroundRegion(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size, size_t idx_seed) {

    const float gamma = 0.15f;
    const float min_normal_dot = std::cos(30.0f * 3.14159265f / 180.0f);

    const size_t min_region_size = 100;

    VoxelCoordinates seed_voxel;

    seed_voxel.x = std::floor(point_cloud.points[idx_seed].x / voxel_size);

    seed_voxel.y = std::floor(point_cloud.points[idx_seed].y / voxel_size);

    seed_voxel.z = std::floor(point_cloud.points[idx_seed].z / voxel_size);

    Eigen::Vector3f plane_normal = data[idx_seed].plane_normal;
    float d = data[idx_seed].d;

    std::vector<size_t> ground_points;

    // Classify points in the initial voxel
    for (size_t idx : voxels.at(seed_voxel)) { // indices of points in the seed voxel

        if (data[idx].isGround) {
            continue;
        }

        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

        float distance = std::abs(plane_normal.dot(p) + d);
        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

        if (distance < gamma && normal_dot > min_normal_dot) {
            ground_points.push_back(idx);
        }
    }

    if (ground_points.size() < 3) {
        return 0;
    }

    // Refit initial plane
    fitPlane(point_cloud, ground_points, plane_normal, d);

    std::queue<VoxelCoordinates> voxel_queue; // Voxels whose neighbours still need to be explored
    std::set<VoxelCoordinates> visited_voxels;

    voxel_queue.push(seed_voxel);
    visited_voxels.insert(seed_voxel);

    // Grow the region
    while (!voxel_queue.empty()) {

        VoxelCoordinates current_voxel = voxel_queue.front();
        voxel_queue.pop();

        for (int dx = -1; dx <= 1; dx++) { // Check all direct neighboring voxels
            for (int dy = -1; dy <= 1; dy++) {
                for (int dz = -1; dz <= 1; dz++) {

                    if (dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }

                    VoxelCoordinates neighbour;

                    neighbour.x = current_voxel.x + dx;
                    neighbour.y = current_voxel.y + dy;
                    neighbour.z = current_voxel.z + dz;

                    if (voxels.find(neighbour) == voxels.end()) { // Check if voxel exists
                        continue;
                    }

                    if (visited_voxels.find(neighbour) != visited_voxels.end()) {
                        continue;
                    }

                    visited_voxels.insert(neighbour);

                    int accepted_points = 0;

                    for (size_t idx : voxels.at(neighbour)) {

                        if (data[idx].isGround) {
                            continue;
                        }

                        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

                        float distance = std::abs(plane_normal.dot(p) + d);

                        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

                        if (distance < gamma && normal_dot > min_normal_dot) {

                            ground_points.push_back(idx);
                            accepted_points++;
                        }
                    }

                    if (accepted_points > 0) {

                        voxel_queue.push(neighbour);

                        fitPlane(point_cloud, ground_points, plane_normal, d);
                    }
                }
            }
        }
    }

    // Reject regions that are too small
    if (ground_points.size() < min_region_size) { // Don't know if necessary
        return 0;
    }

    // Reject regions with an excessively inclined final plane, still relatively horizontal
    if (std::abs(plane_normal.z()) < 0.9f) {
        return 0;
    }

    // Permanently classify accepted ground points
    for (size_t idx : ground_points) {
        data[idx].isGround = true;
    }

    return ground_points.size();
}

void voxelGrowing(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size) {

    std::vector<bool> attempted_seeds(point_cloud.points.size(), false);

    const float search_radii[] = {10.0f, 20.0f, 40.0f, 100.0f};

    const int max_attempts_per_radius = 20;

    size_t total_ground_points = 0;
    int region_count = 0;

    for (float radius : search_radii) {

        std::cout << "Searching seeds within " << radius << " m" << std::endl;

        for (int attempt = 0; attempt < max_attempts_per_radius; attempt++) {

            size_t idx_seed = seedSelection(point_cloud, data, attempted_seeds, radius);

            // No suitable seed remaining
            if (idx_seed == point_cloud.points.size()) {
                break;
            }

            // Prevent selecting the same seed again
            attempted_seeds[idx_seed] = true;

            size_t new_ground_points = growGroundRegion(point_cloud, data, voxels, voxel_size, idx_seed);

            if (new_ground_points == 0) {
                continue;
            }

            region_count++;
            total_ground_points += new_ground_points;

            std::cout << "Region " << region_count << ": " << new_ground_points << " ground points" << std::endl;
        }
    }

    std::cout << "Number of ground regions: " << region_count << std::endl;

    std::cout << "Total ground points: " << total_ground_points << std::endl;

    std::cout << "Ground percentage: " << 100.0f * total_ground_points/ point_cloud.points.size() << "%" << std::endl;
}

void detectGround(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree) {
    std::cout << "Finding neighbours..." << std::endl;
    findNeighbours(point_cloud, data, tree);

    std::cout << "Computing normals..." << std::endl;
    #pragma omp parallel for
    for (int i = 0; i < point_cloud.points.size(); i++) {
        computeNormals(point_cloud, data, i, false); // Non filtered normal 
    }

    std::cout << "Computing filtered normals..." << std::endl;
    #pragma omp parallel for
    for (int i = 0; i < point_cloud.points.size(); i++) {
        computeNormals(point_cloud, data, i, true); // Filtered normal 
    }

    std::cout << "Computing local planarity..." << std::endl;
    #pragma omp parallel for
    for (int i = 0; i < point_cloud.points.size(); i++) {
        computeLocalPlanarity(point_cloud, data, i);
    }

    std::cout << "Voxel decomposition..." << std::endl;
    float voxel_size = 2;
    std::map<VoxelCoordinates, std::vector<size_t>> voxels;

    voxelDecomposition(point_cloud, voxels, voxel_size);
    std::cout << "Number of voxels: " << voxels.size() << std::endl;
    std::cout << "Selecting ground seed..." << std::endl;
    voxelGrowing(point_cloud, data, voxels, voxel_size);
    
}

void exportGround(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data) {

    std::ofstream file("ground_detection.txt");

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        file << point_cloud.points[i].x << " "
             << point_cloud.points[i].y << " "
             << point_cloud.points[i].z << " "
             << data[i].isGround << " "
             << data[i].isSmallObject << "\n";
    }

    file.close();
}