#include "code/FeatureExtractor.h"
#include "code/ImlsMatcher.h"
#include "code/MapManager.h"
#include "code/PointCloud.h"
#include "code/PointCloudAdaptor.h"
#include "code/SmallObjectRemoval.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const int kMapScans = 100;
const size_t kMaxScanPoints = 130000; // MapManager::addScan throws for a scan with more points after small-object removal
const int kSamplesPerList = 100;
const double kOutlierRadius = 0.20;
const double kFirstStepRadius = 1.0; // about one city-speed step between two 10 Hz scans
const float kClusterRadius = 0.5f; // m, small-object clustering, as in the paper (section II); 0.75 was our earlier value
const double kVerticalAngleCorrection = 0.22 * M_PI / 180.0; // rad, the paper's KITTI calibration (section VI-B)

// KITTI's scans have every beam too low, which pitches the estimate nose down as the car drives.
// Raises each point by kVerticalAngleCorrection as seen from the sensor.
void correctVerticalAngle(PointCloud& cloud) {
    const float c = std::cos(kVerticalAngleCorrection), s = std::sin(kVerticalAngleCorrection);
    for (tPoint& p : cloud.points) {
        const float r = std::hypot(p.x, p.y);
        if (r == 0) continue;
        const float k = (r * c - p.z * s) / r;
        p.z = r * s + p.z * c;
        p.x *= k;
        p.y *= k;
    }
}

void toPoints(const PointCloud& cloud, std::vector<Point3D>& points) {
    points.clear();
    for (const tPoint& p : cloud.points) {
        Point3D point;
        point.position = Eigen::Vector3d(p.x, p.y, p.z);
        point.normal = Eigen::Vector3d::Zero();
        points.push_back(point);
    }
}

void savePoses(const std::string& path, const std::vector<Eigen::Isometry3d>& poses) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    file << std::setprecision(9);
    for (const Eigen::Isometry3d& pose : poses) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) file << pose.matrix()(r, c) << (r == 2 && c == 3 ? '\n' : ' ');
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <frames> <output poses.txt> [cluster radius m, default "
                  << kClusterRadius << "]\n";
        return 2;
    }
    const std::string sequenceDir = argv[1];
    const int frames = std::atoi(argv[2]);
    const float clusterRadius = argc == 5 ? std::strtof(argv[4], nullptr) : kClusterRadius;
    if (!(clusterRadius > 0)) {
        std::cerr << "cluster radius must be a positive number of meters, got " << argv[4] << "\n";
        return 2;
    }

    FeatureExtractor extractor(kSamplesPerList, kOutlierRadius, kMaxScanPoints);
    const ImlsMatcher matcher;
    MapManager map(kMapScans, kMaxScanPoints);
    std::vector<Eigen::Isometry3d> poses;
    std::future<void> mapUpdate; // the previous scan's map insert overlaps this scan's preprocessing

    // Task A's KD-Tree is rebuilt in place for every scan so its buffers are reused
    PointCloud cloud;
    PointCloudAdaptor adaptor(cloud);
    KDTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex));
    tree.vAcc_.reserve(kMaxScanPoints);
    SmallObjectRemovalBuffers smallObjectBuffers;
    std::string path;
    std::vector<Point3D> scan;

    for (int frame = 0; frame < frames; ++frame) {
        char name[32];
        std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
        path.assign(sequenceDir).append(name);
        kittiLoader(path, cloud);
        correctVerticalAngle(cloud);
        tree.buildIndex();
        removeSmallObjects(cloud, tree, clusterRadius, smallObjectBuffers);
        toPoints(cloud, scan);
        extractor.computeNormalsAndPlanarity(scan);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (mapUpdate.valid()) mapUpdate.get();
        if (frame > 0) {
            Eigen::Isometry3d guess =
                frame > 1 ? predictNextPose(poses[frame - 2], poses[frame - 1]) : poses[frame - 1];
            if (frame == 1) {
                // Frame 1 has no predicted step and the matcher only recovers errors below r,
                // so match with a wide radius first
                ImlsConfig coarse;
                coarse.r = kFirstStepRadius;
                const FeatureExtractor coarseExtractor(kSamplesPerList, kFirstStepRadius);
                guess = ImlsMatcher(coarse).match(map, coarseExtractor.selectObservabilitySamples(scan, map, guess), guess).pose;
            }
            pose = matcher.match(map, extractor.selectObservabilitySamples(scan, map, guess), guess).pose;
        }
        poses.push_back(pose);
        mapUpdate = std::async(std::launch::async, [&map, world = transformScan(scan, pose)] { map.addScan(world); });

        const Eigen::Vector3d t = pose.translation();
        std::printf("%d %.3f %.3f %.3f\n", frame, t.x(), t.y(), t.z());
        std::fflush(stdout);
    }

    if (mapUpdate.valid()) mapUpdate.get();
    savePoses(argv[3], poses);
    return 0;
}
