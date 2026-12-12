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


PointCloud kittiLoader(const std::string& filename);