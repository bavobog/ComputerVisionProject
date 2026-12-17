#include "KittiLoader.h"

#include <cstdio>
#include <stdexcept>

void kittiLoader(const std::string& filename, std::vector<Point3D>& points) {
    struct Record { // one point as KITTI stores it
        float x, y, z, reflectance;
    };
    const size_t num = 250000; // as many records as the original 4 MB buffer held

    FILE* stream = fopen(filename.c_str(), "rb");
    if (stream == nullptr) {
        throw std::runtime_error("Could not open file");
    }
    std::vector<Record> records(num);
    records.resize(fread(records.data(), sizeof(Record), num, stream));
    fclose(stream);

    points.clear();
    for (const Record& r : records) {
        points.push_back(Point3D{Eigen::Vector3d(r.x, r.y, r.z)});
    }
}
