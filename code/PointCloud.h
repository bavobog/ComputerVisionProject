#pragma once

#include <vector>
#include <Eigen/Dense>

struct tPoint {
    float x;
    float y;
    float z;
    float reflectance;
};

struct PointCloud {
    std::vector<tPoint> points;
};


// Replaces the points of point_cloud with the scan in filename, reusing their memory
void kittiLoader(const std::string& filename, PointCloud& point_cloud);