#include "GroundDetection.h"
#include <iostream>
#include <cmath>
#include <algorithm>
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
    size_t accepted_neighbours[N_NEIGHBOURS]; // on the stack: this runs once per point, in parallel
    size_t num_accepted = 0;
    const float pi = 3.14159265;
    
    for (int i = 0; i < N_NEIGHBOURS; i++) {
        idx_neighbour = data[idx_point].neighbours[i];
        if (std::abs(data[idx_point].filtered_normal.dot(data[idx_neighbour].filtered_normal)) > std::cos(30*pi/180)) {
            accepted_neighbours[num_accepted++] = idx_neighbour;
        } 
    }

    if (num_accepted < 3) {
        data[idx_point].planarity_score = 0;
        return;
    }

    fitPlane(point_cloud, accepted_neighbours, num_accepted, data[idx_point].plane_normal, data[idx_point].d);

    int count = 0;

    for (size_t k = 0; k < num_accepted; k++) {
        size_t i = accepted_neighbours[k];
        Eigen::Vector3f p(point_cloud.points[i].x, point_cloud.points[i].y, point_cloud.points[i].z); 
        float distance = std::abs(data[idx_point].plane_normal.dot(p) + data[idx_point].d);
        if (distance < gamma) {
            count++;
        }
    }
    data[idx_point].planarity_score = count / data[idx_point].density;
}

void voxelDecomposition(const PointCloud& point_cloud, VoxelGrid& voxels, float voxel_size) {
    voxels.entries.clear();
    for (size_t i = 0; i < point_cloud.points.size(); i++) {

            VoxelCoordinates v;

            v.x = std::floor(point_cloud.points[i].x / voxel_size);
            v.y = std::floor(point_cloud.points[i].y / voxel_size);
            v.z = std::floor(point_cloud.points[i].z / voxel_size);

            voxels.entries.emplace_back(v, i);
    }
    std::sort(voxels.entries.begin(), voxels.entries.end()); // by voxel, then point
    voxels.num_voxels = 0;
    for (size_t e = 0; e < voxels.entries.size(); e++) {
        if (e == 0 || !(voxels.entries[e - 1].first == voxels.entries[e].first)) {
            voxels.num_voxels++;
        }
    }
    voxels.visited_from_seed.assign(voxels.entries.size(), point_cloud.points.size()); // no seed yet
}

// Index of the first entry of voxel, or entries.size() if no point lies in it
size_t findVoxel(const VoxelGrid& voxels, const VoxelCoordinates& voxel) {
    auto it = std::lower_bound(voxels.entries.begin(), voxels.entries.end(), voxel,
        [](const std::pair<VoxelCoordinates, size_t>& entry, const VoxelCoordinates& v) { return entry.first < v; });
    if (it == voxels.entries.end() || !(it->first == voxel)) {
        return voxels.entries.size();
    }
    return it - voxels.entries.begin();
}

void fitPlane(const PointCloud& point_cloud, const size_t* idx_points, size_t num_points, Eigen::Vector3f& plane_normal, float& d) {

    if (num_points < 3) {
        return;
    }

    Eigen::Vector3f point_sum = Eigen::Vector3f::Zero();

    for (size_t k = 0; k < num_points; k++) {
        size_t idx = idx_points[k];

        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

        point_sum += p;
    }

    fitPlaneWithSum(point_cloud, idx_points, num_points, point_sum, plane_normal, d);
}

void fitPlaneWithSum(const PointCloud& point_cloud, const size_t* idx_points, size_t num_points, const Eigen::Vector3f& point_sum, Eigen::Vector3f& plane_normal, float& d) {

    if (num_points < 3) {
        return;
    }

    Eigen::Vector3f barycenter = point_sum;
    barycenter /= num_points;

    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();

    for (size_t k = 0; k < num_points; k++) {
        size_t idx = idx_points[k];

        Eigen::Vector3f p(point_cloud.points[idx].x,
                          point_cloud.points[idx].y,
                          point_cloud.points[idx].z);

        Eigen::Vector3f diff = p - barycenter;

        for (int c = 0; c < 3; c++) { // diff * diff^T, lower triangle only
            for (int r = c; r < 3; r++) {
                covariance(r, c) += diff(r) * diff(c);
            }
        }
    }
    covariance(0, 1) = covariance(1, 0); // products commute exactly, so this is the same matrix
    covariance(0, 2) = covariance(2, 0);
    covariance(1, 2) = covariance(2, 1);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);

    if (solver.info() != Eigen::Success) {
        return;
    }

    plane_normal = solver.eigenvectors().col(0);
    d = -plane_normal.dot(barycenter);
}

void seedCandidates(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data, float max_radius, std::vector<size_t>& candidates) {

    const float min_vertical_component = 0.98f;
    const float min_height = -3.0f;
    const float max_height = -1.3f;

    candidates.clear();

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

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

        if (data[i].planarity_score > 0.0f) {
            candidates.push_back(i);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [&data](size_t a, size_t b) {
        if (data[a].planarity_score != data[b].planarity_score) {
            return data[a].planarity_score > data[b].planarity_score;
        }
        return a < b;
    });
}

size_t seedSelection(const std::vector<GroundDetectionData>& data, const std::vector<bool>& attempted_seeds, const std::vector<size_t>& candidates, size_t& next) {

    for (; next < candidates.size(); next++) {
        size_t i = candidates[next];
        if (!data[i].isGround && !attempted_seeds[i]) {
            return i;
        }
    }

    return data.size();
}

size_t growGroundRegion(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, GroundDetectionBuffers& buffers, float voxel_size, size_t idx_seed) {

    const float gamma = 0.15f;
    const float min_normal_dot = std::cos(30.0f * 3.14159265f / 180.0f);

    const size_t min_region_size = 100;

    VoxelCoordinates seed_voxel;

    seed_voxel.x = std::floor(point_cloud.points[idx_seed].x / voxel_size);

    seed_voxel.y = std::floor(point_cloud.points[idx_seed].y / voxel_size);

    seed_voxel.z = std::floor(point_cloud.points[idx_seed].z / voxel_size);

    Eigen::Vector3f plane_normal = data[idx_seed].plane_normal;
    float d = data[idx_seed].d;

    VoxelGrid& voxels = buffers.voxels;
    std::vector<size_t>& ground_points = buffers.ground_points;
    ground_points.clear();
    Eigen::Vector3f ground_sum = Eigen::Vector3f::Zero(); // of ground_points, added in their order

    // Classify points in the initial voxel
    size_t first_entry = findVoxel(voxels, seed_voxel);
    for (size_t e = first_entry; e < voxels.entries.size() && voxels.entries[e].first == seed_voxel; e++) { // points in the seed voxel
        size_t idx = voxels.entries[e].second;

        if (data[idx].isGround) {
            continue;
        }

        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

        float distance = std::abs(plane_normal.dot(p) + d);
        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

        if (distance < gamma && normal_dot > min_normal_dot) {
            ground_points.push_back(idx);
            ground_sum += p;
        }
    }

    if (ground_points.size() < 3) {
        return 0;
    }

    // Refit initial plane
    fitPlaneWithSum(point_cloud, ground_points.data(), ground_points.size(), ground_sum, plane_normal, d);

    std::vector<VoxelCoordinates>& voxel_queue = buffers.voxel_queue; // Voxels whose neighbours still need to be explored
    voxel_queue.clear();
    size_t queue_head = 0;

    voxel_queue.push_back(seed_voxel);
    voxels.visited_from_seed[first_entry] = idx_seed;

    // Grow the region
    while (queue_head < voxel_queue.size()) {

        VoxelCoordinates current_voxel = voxel_queue[queue_head++];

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

                    size_t neighbour_entry = findVoxel(voxels, neighbour);

                    if (neighbour_entry == voxels.entries.size()) { // Check if voxel exists
                        continue;
                    }

                    if (voxels.visited_from_seed[neighbour_entry] == idx_seed) {
                        continue;
                    }

                    voxels.visited_from_seed[neighbour_entry] = idx_seed;

                    int accepted_points = 0;

                    for (size_t e = neighbour_entry; e < voxels.entries.size() && voxels.entries[e].first == neighbour; e++) {
                        size_t idx = voxels.entries[e].second;

                        if (data[idx].isGround) {
                            continue;
                        }

                        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

                        float distance = std::abs(plane_normal.dot(p) + d);

                        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

                        if (distance < gamma && normal_dot > min_normal_dot) {

                            ground_points.push_back(idx);
                            ground_sum += p;
                            accepted_points++;
                        }
                    }

                    if (accepted_points > 0) {

                        voxel_queue.push_back(neighbour);

                        fitPlaneWithSum(point_cloud, ground_points.data(), ground_points.size(), ground_sum, plane_normal, d);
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

void voxelGrowing(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, GroundDetectionBuffers& buffers, float voxel_size) {

    std::vector<bool>& attempted_seeds = buffers.attempted_seeds;
    attempted_seeds.assign(point_cloud.points.size(), false);

    const float search_radii[] = {10.0f, 20.0f, 40.0f, 100.0f};

    const int max_attempts_per_radius = 20;

    size_t total_ground_points = 0;
    int region_count = 0;

    for (float radius : search_radii) {

        std::cout << "Searching seeds within " << radius << " m" << std::endl;

        seedCandidates(point_cloud, data, radius, buffers.seed_candidates);
        size_t next_candidate = 0;

        for (int attempt = 0; attempt < max_attempts_per_radius; attempt++) {

            size_t idx_seed = seedSelection(data, attempted_seeds, buffers.seed_candidates, next_candidate);

            // No suitable seed remaining
            if (idx_seed == point_cloud.points.size()) {
                break;
            }

            // Prevent selecting the same seed again
            attempted_seeds[idx_seed] = true;

            size_t new_ground_points = growGroundRegion(point_cloud, data, buffers, voxel_size, idx_seed);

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

void detectGround(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree, GroundDetectionBuffers& buffers) {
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

    voxelDecomposition(point_cloud, buffers.voxels, voxel_size);
    std::cout << "Number of voxels: " << buffers.voxels.num_voxels << std::endl;
    std::cout << "Selecting ground seed..." << std::endl;
    voxelGrowing(point_cloud, data, buffers, voxel_size);
    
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