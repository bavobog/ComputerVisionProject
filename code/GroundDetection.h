#pragma once
#include <cstddef>
#include "Point3D.h"
#include <utility>
#include <vector>
#include <Eigen/Dense>

#define N_NEIGHBOURS 50 // 50 was recommended

struct GroundDetectionData {
    double density;
    size_t neighbours[N_NEIGHBOURS];
    double distances[N_NEIGHBOURS];
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    Eigen::Vector3d filtered_normal = Eigen::Vector3d::Zero();
    Eigen::Vector3d plane_normal = Eigen::Vector3d::Zero();
    double d;
    double planarity_score;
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

// The voxels as (voxel, point) pairs sorted by voxel, then point: the points of a voxel are one
// contiguous run in increasing point order. A voxel is named by the index of its first entry.
struct VoxelGrid {
    std::vector<std::pair<VoxelCoordinates, size_t>> entries;
    std::vector<size_t> visited_from_seed; // per voxel: seed of the region that last visited it
    size_t num_voxels = 0;
};

// Buffers detectGround keeps from scan to scan, so that it allocates only while they grow
struct GroundDetectionBuffers {
    VoxelGrid voxels;
    std::vector<bool> attempted_seeds;
    std::vector<size_t> seed_candidates; // for the current search radius, best first
    std::vector<size_t> ground_points;
    std::vector<VoxelCoordinates> voxel_queue; // read from a head index instead of popped
};

void findNeighbours(const std::vector<Point3D>& point_cloud,  std::vector<GroundDetectionData>& data, const ScanKDTree& tree);
void computeNormals(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data,  size_t idx_point, bool filter);
void computeLocalPlanarity(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, size_t idx_point);
void voxelDecomposition(const std::vector<Point3D>& point_cloud, VoxelGrid& voxels, double voxel_size);
size_t findVoxel(const VoxelGrid& voxels, const VoxelCoordinates& voxel);
void fitPlane(const std::vector<Point3D>& point_cloud, const size_t* idx_points, size_t num_points, Eigen::Vector3d& plane_normal, double& d);
// fitPlane for a caller that keeps point_sum, the points added in idx_points order, as it adds points
void fitPlaneWithSum(const std::vector<Point3D>& point_cloud, const size_t* idx_points, size_t num_points, const Eigen::Vector3d& point_sum, Eigen::Vector3d& plane_normal, double& d);
// The points that pass the seed tests within max_radius, highest planarity score first, then lowest index
void seedCandidates(const std::vector<Point3D>& point_cloud, const std::vector<GroundDetectionData>& data, double max_radius, std::vector<size_t>& candidates);
// The first of candidates from next on that is neither ground nor attempted, or data.size() if none.
// Points only ever become ground or attempted, so next only moves forward.
size_t seedSelection(const std::vector<GroundDetectionData>& data, const std::vector<bool>& attempted_seeds, const std::vector<size_t>& candidates, size_t& next);
void growGroundRegion(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, GroundDetectionBuffers& buffers, double voxel_size, size_t idx_seed);
void voxelGrowing(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, GroundDetectionBuffers& buffers, double voxel_size);
void detectGround(const std::vector<Point3D>& point_cloud, std::vector<GroundDetectionData>& data, const ScanKDTree& tree, GroundDetectionBuffers& buffers);