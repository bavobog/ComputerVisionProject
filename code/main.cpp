#include "code/FeatureExtractor.h"
#include "code/ImlsMatcher.h"
#include "code/MapManager.h"
#include "code/PointCloud.h"
#include "code/PointCloudAdaptor.h"
#include "code/SmallObjectRemoval.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const int kMapScans = 100;
const size_t kMaxScanPoints = 130000; // KITTI HDL-64 scans have at most about 125k points
const int kSamplesPerList = 100;
const double kOutlierRadius = 0.20;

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
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <frames> <output poses.txt>\n";
        return 2;
    }
    const std::string sequenceDir = argv[1];
    const int frames = std::atoi(argv[2]);

    FeatureExtractor extractor(kSamplesPerList, kOutlierRadius, kMaxScanPoints);
    ImlsMatcher matcher(ImlsConfig{}, 9 * kSamplesPerList);
    MapManager map(kMapScans, kMaxScanPoints);
    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(frames > 0 ? frames : 0);

    // Task A's KD-Tree is rebuilt in place for every scan so its buffers are reused
    PointCloud cloud;
    cloud.points.reserve(kMaxScanPoints);
    PointCloudAdaptor adaptor(cloud);
    KDTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex));
    tree.vAcc_.reserve(kMaxScanPoints);
    tree.pool_.reserve(kMaxScanPoints * 16); // its nodes take at most 12 bytes per point on KITTI
    SmallObjectWorkspace smallObjects(kMaxScanPoints);

    std::vector<Point3D> scan;
    scan.reserve(kMaxScanPoints);

    std::vector<Point3D> worldScan;
    worldScan.reserve(kMaxScanPoints);
    std::vector<Point3D> samples;
    samples.reserve(9 * kSamplesPerList);

    std::string path;
    path.reserve(sequenceDir.size() + 32);

    for (int frame = 0; frame < frames; ++frame) {
        char name[32];
        std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
        path.assign(sequenceDir);
        path += name;
        kittiLoader(path, cloud);
        tree.buildIndex();
        removeSmallObjects(cloud, tree, smallObjects);
        toPoints(cloud, scan);
        extractor.computeNormalsAndPlanarity(scan);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (frame > 0) {
            const Eigen::Isometry3d guess =
                frame > 1 ? predictNextPose(poses[frame - 2], poses[frame - 1]) : poses[frame - 1];
            extractor.selectObservabilitySamples(scan, map, guess, samples);
            pose = matcher.match(map, samples, guess).pose;
        }
        poses.push_back(pose);
        transformScan(scan, pose, worldScan);
        map.addScan(worldScan);

        const Eigen::Vector3d t = pose.translation();
        std::printf("%d %.3f %.3f %.3f\n", frame, t.x(), t.y(), t.z());
        std::fflush(stdout);
    }

    savePoses(argv[3], poses);
    return 0;
}
