#include "PointCloud.h"
#include <cstdio>
#include <stdexcept>


void kittiLoader(const std::string& filename, PointCloud& point_cloud) {
    // read at most 250,000 records, as many as the original 4 MB buffer held, straight into the cloud
    const size_t num = 250000;
    static_assert(sizeof(tPoint) == 4 * sizeof(float), "a tPoint must be one KITTI record");

    // load point cloud
    FILE *stream;
    stream = fopen(filename.c_str(), "rb");

    if (stream == nullptr) {
        throw std::runtime_error("Could not open file");
    }
    setvbuf(stream, nullptr, _IONBF, 0); // fread fills the cloud directly, so no stdio buffer
    point_cloud.points.resize(num);
    point_cloud.points.resize(fread(point_cloud.points.data(), sizeof(tPoint), num, stream)); // drops a partial record
    fclose(stream);
}