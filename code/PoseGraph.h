#pragma once

#include <Eigen/Geometry>

#include <vector>

// A loop: frame j seen from frame i, T_i^-1 T_j = relative
struct LoopEdge {
    int i = 0, j = 0;
    Eigen::Isometry3d relative = Eigen::Isometry3d::Identity();
};

// Gauss-Newton on SE(3) with frame 0 fixed. Each consecutive pair keeps its motion in poses as an odometry
// edge whose sigma grows with the step length; each loop pulls T_j toward T_i * relative, under a Cauchy kernel
// so that one wrong loop moves little.
std::vector<Eigen::Isometry3d> optimizePoseGraph(const std::vector<Eigen::Isometry3d>& poses,
                                                 const std::vector<LoopEdge>& loops);
