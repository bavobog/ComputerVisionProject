#pragma once
#include <cstddef>
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include <vector>
#include <Eigen/Dense>

#define N_NEIGHBOURS 50 // 50 was recommended

struct GroundDetectionData {
    float density;
    size_t neighbours[50];
    float distances[50];
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
    Eigen::Vector3f filtered_normal = Eigen::Vector3f::Zero();
    Eigen::Vector3f plane_normal = Eigen::Vector3f::Zero();
    float d;
    float planarity_score;
    bool isGround = false;
    bool isSmallObject = false;
};

struct VoxelCoordinates {
    int x;
    int y;
    int z;

    bool operator<(const VoxelCoordinates& other) const {
        if (x != other.x) {
            return x < other.x;
        }
        if (y != other.y) {
            return y < other.y;
        }
        return z < other.z;
    }

    bool operator==(const VoxelCoordinates& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelEntry {
    VoxelCoordinates voxel;
    size_t point;
};

// Voxels as (voxel, point) pairs sorted by voxel, then by point index: each voxel's points are one
// contiguous run in increasing point order. A voxel is identified by the index of its first entry.
struct VoxelGrid {
    std::vector<VoxelEntry> entries;
    std::vector<bool> visited; // per voxel, at the index of its first entry
    size_t num_voxels = 0;
};

// Buffers detectGround reuses from scan to scan
struct GroundDetectionWorkspace {
    std::vector<size_t> accepted_neighbours;
    VoxelGrid voxels;
    std::vector<bool> attempted_seeds;
    std::vector<size_t> ground_points;
    std::vector<VoxelCoordinates> voxel_queue; // consumed from a head index instead of popped

    void reserve(size_t max_points);
};

void findNeighbours(const PointCloud& point_cloud,  std::vector<GroundDetectionData>& data, const KDTree& tree);
void computeNormals(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data,  size_t idx_point, bool filter);
void computeLocalPlanarity(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point, std::vector<size_t>& accepted_neighbours);
void voxelDecomposition(const PointCloud& point_cloud, VoxelGrid& voxels, float voxel_size);
size_t findVoxel(const VoxelGrid& voxels, const VoxelCoordinates& voxel);
void fitPlane(const PointCloud& point_cloud, const std::vector<size_t>& ground_points, Eigen::Vector3f& plane_normal, float& d);
size_t seedSelection(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data, const std::vector<bool>& attempted_seeds, float max_radius);
size_t growGroundRegion(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, VoxelGrid& voxels, float voxel_size, size_t idx_seed, std::vector<size_t>& ground_points, std::vector<VoxelCoordinates>& voxel_queue);
void voxelGrowing(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, float voxel_size, GroundDetectionWorkspace& workspace);
void detectGround(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree, GroundDetectionWorkspace& workspace);
void exportGround(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data);