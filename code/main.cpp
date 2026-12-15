#include "FeatureExtractor.h"
#include "ImlsMatcher.h"
#include "MapManager.h"
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "SmallObjectRemoval.h"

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
const size_t kMaxScanPoints = 130000; // MapManager::addScan throws for a scan with more points after small-object removal
const int kSamplesPerList = 100;
const double kOutlierRadius = 0.20;

void toPoints(const PointCloud& cloud, std::vector<Point3D>& points) {
    points.clear();
    for (const KittiPoint& p : cloud.points) {
        Point3D point;
        point.position = Eigen::Vector3d(p.x, p.y, p.z);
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
    const ImlsMatcher matcher;
    MapManager map(kMapScans, kMaxScanPoints);
    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(frames > 0 ? frames : 0);

    // The small-object removal KD-Tree is rebuilt in place for every scan so its buffers are reused
    PointCloud cloud;
    cloud.points.reserve(kMaxScanPoints);
    PointCloudAdaptor adaptor(cloud);
    KDTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex));
    tree.vAcc_.reserve(kMaxScanPoints);
    SmallObjectWorkspace smallObjects(kMaxScanPoints);

    std::vector<Point3D> scan;
    scan.reserve(kMaxScanPoints);

    std::string path;
    path.reserve(sequenceDir.size() + 32);

    for (int frame = 0; frame < frames; ++frame) {
        char name[32];
        std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
        path.assign(sequenceDir);
        path += name;
        loadKittiScan(path, cloud);
        tree.buildIndex();
        const SmallObjectStats removal = removeSmallObjects(cloud, tree, smallObjects);
        std::fprintf(stderr, "frame %d: %zu points, %zu ground in %zu regions, %zu clusters, %zu small-object points removed\n",
                     frame, removal.points, removal.ground.points, removal.ground.regions, removal.clusters,
                     removal.removed_points);
        toPoints(cloud, scan);
        extractor.computeNormalsAndPlanarity(scan);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (frame > 0) {
            const Eigen::Isometry3d guess =
                frame > 1 ? predictNextPose(poses[frame - 2], poses[frame - 1]) : poses[frame - 1];
            const MatchResult icp = matcher.match(map, extractor.selectObservabilitySamples(scan, map, guess), guess);
            pose = icp.pose;
            if (icp.correspondences < matcher.config().min_correspondences) {
                std::fprintf(stderr, "frame %d: warning: ICP stopped with %zu correspondences (minimum %zu) after %d iterations%s\n",
                             frame, icp.correspondences, matcher.config().min_correspondences, icp.iterations,
                             icp.iterations == 0 ? "; keeping the predicted pose" : "");
            } else if (!icp.converged) {
                std::fprintf(stderr, "frame %d: warning: ICP did not converge in %d iterations\n", frame, icp.iterations);
            }
        }
        poses.push_back(pose);
        map.addScan(transformScan(scan, pose));

        const Eigen::Vector3d t = pose.translation();
        std::printf("%d %.3f %.3f %.3f\n", frame, t.x(), t.y(), t.z());
        std::fflush(stdout);
    }

    savePoses(argv[3], poses);
    return 0;
}
