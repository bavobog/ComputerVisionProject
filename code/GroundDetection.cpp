#include "GroundDetection.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {

constexpr float kPi = 3.14159265f;

// Two normals within 30 degrees of each other belong to the same surface
const float kMinNormalDot = std::cos(30.0f * kPi / 180.0f);

// Local planarity: accepted neighbors closer than this to the fitted plane are inliers (m)
constexpr float kPlanarityGamma = 0.05f;

// Seed selection
constexpr float kSeedMinNormalZ = 0.98f;        // the seed's plane must be this close to horizontal
constexpr float kSeedMinHeight = -3.0f;         // seed height range relative to the sensor (m)
constexpr float kSeedMaxHeight = -1.3f;
constexpr float kSeedMaxPlaneDistance = 0.05f;  // the seed must lie this close to its own plane (m)
constexpr float kSeedSearchRadii[] = {10.0f, 20.0f, 40.0f, 100.0f}; // searched in turn (m)
constexpr int kMaxSeedAttemptsPerRadius = 20;

// Region growing
constexpr float kVoxelSize = 2.0f;              // m
constexpr float kRegionGamma = 0.15f;           // ground points lie this close to the region's plane (m)
constexpr size_t kMinRegionSize = 100;          // smaller regions are rejected
constexpr float kRegionMinNormalZ = 0.9f;       // the final plane must be at least this horizontal

} // namespace

void GroundDetectionWorkspace::reserve(size_t max_points) {
    accepted_neighbors.reserve(kNumNeighbors);
    voxels.entries.reserve(max_points);
    voxels.visited.reserve(max_points);
    attempted_seeds.reserve(max_points);
    ground_points.reserve(max_points);
    voxel_queue.reserve(max_points);
}

void findNeighbors(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree) {

    size_t indices[kNumNeighbors + 1]; // the search also returns the point itself
    float squared_distances[kNumNeighbors + 1];
    float query[3]; // Coordinates of point

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        query[0] = point_cloud.points[i].x;
        query[1] = point_cloud.points[i].y;
        query[2] = point_cloud.points[i].z;

        size_t found = tree.knnSearch(query, kNumNeighbors + 1, indices, squared_distances);
        if (found < kNumNeighbors + 1) {
            throw std::runtime_error("Not enough neighbors found");
        }

        for (size_t j = 0; j < kNumNeighbors; j++) {
            data[i].neighbors[j] = indices[j + 1];
            data[i].squared_distances[j] = squared_distances[j + 1];
        }
        data[i].density = kNumNeighbors / (kPi * data[i].squared_distances[kNumNeighbors - 1]);
    }
}

void computeNormals(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point, bool filter) {
    float weights[kNumNeighbors];
    float sum_weights = 0;
    Eigen::Vector3f barycenter = Eigen::Vector3f::Zero();
    bool accepted[kNumNeighbors];
    size_t idx_neighbor;

    for (size_t i = 0; i < kNumNeighbors; i++) {
        if (filter) {
            idx_neighbor = data[idx_point].neighbors[i];
            accepted[i] = std::abs(data[idx_point].normal.dot(data[idx_neighbor].normal)) > kMinNormalDot;
        }
        else {
            accepted[i] = true;
        }
    }

    for (size_t i = 0; i < kNumNeighbors; i++) {

        if (!accepted[i]) {
            continue;
        }

        weights[i] = std::exp(-2 * (data[idx_point].squared_distances[i] / data[idx_point].squared_distances[kNumNeighbors - 1]));

        idx_neighbor = data[idx_point].neighbors[i];
        Eigen::Vector3f p(point_cloud.points[idx_neighbor].x, point_cloud.points[idx_neighbor].y, point_cloud.points[idx_neighbor].z);

        sum_weights += weights[i];
        barycenter += weights[i] * p;
    }

    barycenter = barycenter / sum_weights;
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();

    for (size_t i = 0; i < kNumNeighbors; i++) {
        if (!accepted[i]) {
            continue;
        }
        idx_neighbor = data[idx_point].neighbors[i];
        Eigen::Vector3f p(point_cloud.points[idx_neighbor].x, point_cloud.points[idx_neighbor].y, point_cloud.points[idx_neighbor].z);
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

void computeLocalPlanarity(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point, std::vector<size_t>& accepted_neighbors) {
    size_t idx_neighbor;
    accepted_neighbors.clear();

    for (size_t i = 0; i < kNumNeighbors; i++) {
        idx_neighbor = data[idx_point].neighbors[i];
        if (std::abs(data[idx_point].filtered_normal.dot(data[idx_neighbor].filtered_normal)) > kMinNormalDot) {
            accepted_neighbors.push_back(idx_neighbor);
        }
    }

    if (accepted_neighbors.size() < 3) {
        data[idx_point].planarity_score = 0;
        return;
    }

    fitPlane(point_cloud, accepted_neighbors, data[idx_point].plane_normal, data[idx_point].d);

    int count = 0;

    for (size_t i : accepted_neighbors) {
        Eigen::Vector3f p(point_cloud.points[i].x, point_cloud.points[i].y, point_cloud.points[i].z);
        float distance = std::abs(data[idx_point].plane_normal.dot(p) + data[idx_point].d);
        if (distance < kPlanarityGamma) {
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

        voxels.entries.push_back(VoxelEntry{v, i});
    }

    std::sort(voxels.entries.begin(), voxels.entries.end(), [](const VoxelEntry& a, const VoxelEntry& b) {
        if (!(a.voxel == b.voxel)) {
            return a.voxel < b.voxel;
        }
        return a.point < b.point;
    });

    voxels.num_voxels = 0;
    for (size_t e = 0; e < voxels.entries.size(); e++) {
        if (e == 0 || !(voxels.entries[e].voxel == voxels.entries[e - 1].voxel)) {
            voxels.num_voxels++;
        }
    }
}

// Index of the voxel's first entry, or voxels.entries.size() if the voxel holds no points
size_t findVoxel(const VoxelGrid& voxels, const VoxelCoordinates& voxel) {
    auto it = std::lower_bound(voxels.entries.begin(), voxels.entries.end(), voxel,
                               [](const VoxelEntry& entry, const VoxelCoordinates& v) { return entry.voxel < v; });
    if (it == voxels.entries.end() || !(it->voxel == voxel)) {
        return voxels.entries.size();
    }
    return it - voxels.entries.begin();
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

    float best_score = 0.0f;
    size_t idx_seed = point_cloud.points.size();

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        if (data[i].isGround || attempted_seeds[i]) {
            continue;
        }

        if (std::abs(data[i].plane_normal.z()) < kSeedMinNormalZ) {
            continue;
        }

        float x = point_cloud.points[i].x;
        float y = point_cloud.points[i].y;
        float z = point_cloud.points[i].z;

        if (x*x + y*y > max_radius*max_radius) {
            continue;
        }

        if (z < kSeedMinHeight || z > kSeedMaxHeight) {
            continue;
        }

        Eigen::Vector3f p(x, y, z);

        float distance = std::abs(data[i].plane_normal.dot(p) + data[i].d);

        if (distance > kSeedMaxPlaneDistance) {
            continue;
        }

        if (data[i].planarity_score > best_score) {
            best_score = data[i].planarity_score;
            idx_seed = i;
        }
    }

    return idx_seed;
}

size_t growGroundRegion(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, VoxelGrid& voxels, float voxel_size, size_t idx_seed, std::vector<size_t>& ground_points, std::vector<VoxelCoordinates>& voxel_queue) {

    VoxelCoordinates seed_voxel;

    seed_voxel.x = std::floor(point_cloud.points[idx_seed].x / voxel_size);
    seed_voxel.y = std::floor(point_cloud.points[idx_seed].y / voxel_size);
    seed_voxel.z = std::floor(point_cloud.points[idx_seed].z / voxel_size);

    Eigen::Vector3f plane_normal = data[idx_seed].plane_normal;
    float d = data[idx_seed].d;

    ground_points.clear();
    const size_t seed_entry = findVoxel(voxels, seed_voxel);

    // Classify points in the initial voxel
    for (size_t e = seed_entry; e < voxels.entries.size() && voxels.entries[e].voxel == seed_voxel; e++) { // points in the seed voxel
        size_t idx = voxels.entries[e].point;

        if (data[idx].isGround) {
            continue;
        }

        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

        float distance = std::abs(plane_normal.dot(p) + d);
        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

        if (distance < kRegionGamma && normal_dot > kMinNormalDot) {
            ground_points.push_back(idx);
        }
    }

    if (ground_points.size() < 3) {
        return 0;
    }

    // Refit initial plane
    fitPlane(point_cloud, ground_points, plane_normal, d);

    voxel_queue.clear(); // Voxels whose neighbors still need to be explored
    size_t queue_head = 0;
    voxels.visited.assign(voxels.entries.size(), false);

    voxel_queue.push_back(seed_voxel);
    voxels.visited[seed_entry] = true;

    // Grow the region
    while (queue_head < voxel_queue.size()) {

        VoxelCoordinates current_voxel = voxel_queue[queue_head++];

        for (int dx = -1; dx <= 1; dx++) { // Check all direct neighboring voxels
            for (int dy = -1; dy <= 1; dy++) {
                for (int dz = -1; dz <= 1; dz++) {

                    if (dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }

                    VoxelCoordinates neighbor;

                    neighbor.x = current_voxel.x + dx;
                    neighbor.y = current_voxel.y + dy;
                    neighbor.z = current_voxel.z + dz;

                    const size_t neighbor_entry = findVoxel(voxels, neighbor);

                    if (neighbor_entry == voxels.entries.size()) { // Check if voxel exists
                        continue;
                    }

                    if (voxels.visited[neighbor_entry]) {
                        continue;
                    }

                    voxels.visited[neighbor_entry] = true;

                    int accepted_points = 0;

                    for (size_t e = neighbor_entry; e < voxels.entries.size() && voxels.entries[e].voxel == neighbor; e++) {
                        size_t idx = voxels.entries[e].point;

                        if (data[idx].isGround) {
                            continue;
                        }

                        Eigen::Vector3f p(point_cloud.points[idx].x, point_cloud.points[idx].y, point_cloud.points[idx].z);

                        float distance = std::abs(plane_normal.dot(p) + d);

                        float normal_dot = std::abs(plane_normal.dot(data[idx].filtered_normal));

                        if (distance < kRegionGamma && normal_dot > kMinNormalDot) {

                            ground_points.push_back(idx);
                            accepted_points++;
                        }
                    }

                    if (accepted_points > 0) {

                        voxel_queue.push_back(neighbor);

                        fitPlane(point_cloud, ground_points, plane_normal, d);
                    }
                }
            }
        }
    }

    // Reject regions that are too small
    if (ground_points.size() < kMinRegionSize) {
        return 0;
    }

    // Reject regions with an excessively inclined final plane, still relatively horizontal
    if (std::abs(plane_normal.z()) < kRegionMinNormalZ) {
        return 0;
    }

    // Permanently classify accepted ground points
    for (size_t idx : ground_points) {
        data[idx].isGround = true;
    }

    return ground_points.size();
}

GroundStats voxelGrowing(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, float voxel_size, GroundDetectionWorkspace& workspace) {

    std::vector<bool>& attempted_seeds = workspace.attempted_seeds;
    attempted_seeds.assign(point_cloud.points.size(), false);

    GroundStats stats;

    for (float radius : kSeedSearchRadii) {

        for (int attempt = 0; attempt < kMaxSeedAttemptsPerRadius; attempt++) {

            size_t idx_seed = seedSelection(point_cloud, data, attempted_seeds, radius);

            // No suitable seed remaining
            if (idx_seed == point_cloud.points.size()) {
                break;
            }

            // Prevent selecting the same seed again
            attempted_seeds[idx_seed] = true;

            size_t new_ground_points = growGroundRegion(point_cloud, data, workspace.voxels, voxel_size, idx_seed, workspace.ground_points, workspace.voxel_queue);

            if (new_ground_points == 0) {
                continue;
            }

            stats.regions++;
            stats.points += new_ground_points;
        }
    }

    return stats;
}

GroundStats detectGround(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree, GroundDetectionWorkspace& workspace) {
    findNeighbors(point_cloud, data, tree);

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        computeNormals(point_cloud, data, i, false); // Non filtered normal
    }

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        computeNormals(point_cloud, data, i, true); // Filtered normal
    }

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        computeLocalPlanarity(point_cloud, data, i, workspace.accepted_neighbors);
    }

    voxelDecomposition(point_cloud, workspace.voxels, kVoxelSize);
    return voxelGrowing(point_cloud, data, kVoxelSize, workspace);
}

void exportGround(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data, const std::string& path) {

    std::ofstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open " + path);
    }

    for (size_t i = 0; i < point_cloud.points.size(); i++) {

        file << point_cloud.points[i].x << " "
             << point_cloud.points[i].y << " "
             << point_cloud.points[i].z << " "
             << data[i].isGround << " "
             << data[i].isSmallObject << "\n";
    }
}
