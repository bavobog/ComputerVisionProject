#pragma once

#include <Eigen/Core>

struct Point3D {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double a2d = 0.0; // Planarity factor
};
