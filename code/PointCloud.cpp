#include "PointCloud.h"
#include <algorithm>
#include <fcntl.h>
#include <fstream>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#ifndef O_BINARY
#define O_BINARY 0 // only Windows opens files in text mode by default
#endif


PointCloud kittiLoader(const std::string& filename) {
    PointCloud point_cloud;
    kittiLoader(filename, point_cloud);
    return point_cloud;
}

void kittiLoader(const std::string& filename, PointCloud& point_cloud) {
    // tPoint has the layout of a file record (x, y, z, reflectance), so records are read straight into the cloud
    static_assert(sizeof(tPoint) == 4 * sizeof(float), "tPoint must match a KITTI record");
    // read at most 250k points (1,000,000 floats)
    const size_t max_points = 250000;

    // load point cloud, with POSIX I/O because fopen allocates a FILE on every call
    int fd = open(filename.c_str(), O_RDONLY | O_BINARY);

    if (fd < 0) {
        throw std::runtime_error("Could not open file");
    }
    // size the cloud from the file length so it only grows for a larger scan than it has held
    size_t num = max_points;
    const auto bytes = lseek(fd, 0, SEEK_END);
    if (bytes >= 0) {
        num = std::min(num, static_cast<size_t>(bytes) / sizeof(tPoint));
        lseek(fd, 0, SEEK_SET);
    }
    point_cloud.points.resize(num);

    // read whole records until the cloud is full or the file ends
    char* buffer = reinterpret_cast<char*>(point_cloud.points.data());
    const size_t wanted = num * sizeof(tPoint);
    size_t got = 0;
    while (got < wanted) {
        const auto n = read(fd, buffer + got, static_cast<unsigned>(wanted - got));
        if (n <= 0) break;
        got += static_cast<size_t>(n);
    }
    point_cloud.points.resize(got / sizeof(tPoint));
    close(fd);
}