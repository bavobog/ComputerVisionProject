#pragma once

#include <Eigen/Geometry>

#include <vector>

// A loop constraint: frame j seen from frame i, T_i^-1 T_j = relative
struct LoopEdge {
    int i = 0, j = 0;
    Eigen::Isometry3d relative = Eigen::Isometry3d::Identity();
};

struct PoseGraphConfig {
    double odometry_sigma_t = 0.01; // m per m of step
    double odometry_sigma_r = 2e-4; // rad per m of step
    double loop_sigma_t = 0.05;     // m
    double loop_sigma_r = 1e-3;     // rad
    double loop_cauchy = 3.0;       // Cauchy kernel scale on a loop edge's whitened residual
    int iterations = 30;
};

// Gauss-Newton on SE(3) with frame 0 fixed. Each consecutive pair keeps its measured motion as an
// odometry edge whose sigma grows with the step length; loops pull T_j toward T_i * relative.
std::vector<Eigen::Isometry3d> optimizePoseGraph(const std::vector<Eigen::Isometry3d>& poses,
                                                 const std::vector<LoopEdge>& loops,
                                                 const PoseGraphConfig& config = PoseGraphConfig{});
