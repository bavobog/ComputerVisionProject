#pragma once
#include <cstddef>
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include <vector>
#include <map>
#include <Eigen/dense>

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
};

void findNeighbours(const PointCloud& point_cloud,  std::vector<GroundDetectionData>& data, const KDTree& tree);
void computeNormals(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data,  size_t idx_point, bool filter);
void computeLocalPlanarity(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point);
void voxelDecomposition(const PointCloud& point_cloud, std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size);
void fitPlane(const PointCloud& point_cloud, const std::vector<size_t>& ground_points, Eigen::Vector3f& plane_normal, float& d);
size_t seedSelection(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data, const std::vector<bool>& attempted_seeds, float max_radius);
size_t growGroundRegion(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size, size_t idx_seed);
void voxelGrowing(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, std::map<VoxelCoordinates, std::vector<size_t>>& voxels, float voxel_size);
void detectGround(const PointCloud& point_cloud, std::vector<GroundDetectionData>& data, const KDTree& tree);
void exportGround(const PointCloud& point_cloud, const std::vector<GroundDetectionData>& data);