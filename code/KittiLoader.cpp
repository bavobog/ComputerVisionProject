#include "KittiLoader.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {

// rad. The paper's KITTI calibration (section VI-B) is 0.22 deg; at 0.18 deg the pitch drift per metre is near zero
// on every recording day (README, Differences from the paper)
const double kVerticalAngleCorrection = 0.18 * M_PI / 180.0;

// KITTI's scans have every beam too low.
// Raises each point by kVerticalAngleCorrection as seen from the sensor.
void correctVerticalAngle(std::vector<Point3D>& scan) {
    const double c = std::cos(kVerticalAngleCorrection), s = std::sin(kVerticalAngleCorrection);
    for (Point3D& point : scan) {
        Eigen::Vector3d& p = point.position;
        const double r = std::hypot(p.x(), p.y());
        if (r == 0) continue;
        const double k = (r * c - p.z() * s) / r;
        p.z() = r * s + p.z() * c;
        p.x() *= k;
        p.y() *= k;
    }
}

} // namespace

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

void loadKittiScan(const std::string& sequenceDir, int frame, std::vector<Point3D>& points) {
    char name[32];
    std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
    kittiLoader(sequenceDir + name, points);
    correctVerticalAngle(points);
}
