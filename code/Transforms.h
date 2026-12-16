#pragma once

#include "Point3D.h"

#include <Eigen/Geometry>
#include <vector>

// Transform a scan's positions (R * p + t) and normals (R * n) into another frame.
std::vector<Point3D> transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose);

// Constant-velocity pose prediction: T_pred = T_prev * (T_prev_prev^-1 * T_prev).
Eigen::Isometry3d predictNextPose(
    const Eigen::Isometry3d& prev_prev_pose,
    const Eigen::Isometry3d& prev_pose);
