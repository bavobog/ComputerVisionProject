#pragma once

#include <string>
#include <vector>

// One record of a KITTI velodyne scan
struct KittiPoint {
    float x;
    float y;
    float z;
    float reflectance;
};

struct PointCloud {
    std::vector<KittiPoint> points;
};

// Reads at most 250k points from a KITTI .bin scan. Throws std::runtime_error if the file
// cannot be opened.
PointCloud loadKittiScan(const std::string& filename);
// Same, reading into an existing cloud so its buffer is reused
void loadKittiScan(const std::string& filename, PointCloud& point_cloud);
