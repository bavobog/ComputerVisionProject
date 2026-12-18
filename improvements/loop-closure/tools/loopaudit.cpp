// Reporting only: how well each accepted loop of a loopclose log fits the scans, next to ground truth.
// KITTI's ground truth is not consistent at revisits (metres, mostly in height), so the error against
// it alone cannot tell a false loop from a ground-truth error. Prints, per accepted loop, the fraction
// of scan j's structure points (more than 0.5 m above its ground, within 25 m, one per 0.3 m voxel) that
// lie within 0.3 m of scans i-4..i+4 (frame i, estimated poses) under three poses:
//   measured loop | ground-truth x, y, yaw with the loop's z, roll, pitch | full ground truth
// then the horizontal distance (m) and yaw difference (deg) between the loop and ground truth.
//
// usage: loopaudit <sequence dir> <estimated poses> <ground truth, Velodyne frame> <loops log> [elevation deg]
#include "KittiLoader.h"
#include "MapManager.h"
#include "VerticalAngle.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using Pose = Eigen::Isometry3d;

std::vector<Pose> readPoses(const std::string& path) {
    std::ifstream file(path);
    std::vector<Pose> poses;
    double v[12];
    while (file >> v[0]) {
        for (int k = 1; k < 12; ++k) file >> v[k];
        Pose pose = Pose::Identity();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) pose.matrix()(r, c) = v[4 * r + c];
        }
        poses.push_back(pose);
    }
    return poses;
}

std::vector<Eigen::Vector3d> loadScan(const std::string& dir, int frame, double elevation) {
    char name[32];
    std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
    std::vector<Point3D> points;
    kittiLoader(dir + name, points);
    correctVerticalAngle(points, elevation);
    std::vector<Eigen::Vector3d> out;
    for (const Point3D& p : points) out.push_back(p.position);
    return out;
}

std::vector<Eigen::Vector3d> structurePoints(const std::vector<Eigen::Vector3d>& scan) {
    std::vector<double> near;
    for (const Eigen::Vector3d& p : scan) {
        if (p.head<2>().norm() < 10) near.push_back(p.z());
    }
    std::nth_element(near.begin(), near.begin() + near.size() / 10, near.end());
    const double ground = near[near.size() / 10];
    std::unordered_set<long long> seen;
    std::vector<Eigen::Vector3d> out;
    for (const Eigen::Vector3d& p : scan) {
        if (p.head<2>().norm() > 25 || p.z() < ground + 0.5) continue;
        const long long key = (static_cast<long long>(std::floor(p.x() / 0.3)) + 4096) * 100000000LL +
                              (static_cast<long long>(std::floor(p.y() / 0.3)) + 4096) * 10000 +
                              static_cast<long long>(std::floor(p.z() / 0.3)) + 4096;
        if (seen.insert(key).second) out.push_back(p);
    }
    return out;
}

double yawOf(const Eigen::Matrix3d& R) { return std::atan2(R(1, 0), R(0, 0)); }

} // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <estimated poses> <ground truth, Velodyne frame> <loops log> [elevation deg]\n";
        return 2;
    }
    const std::string dir = argv[1];
    const std::vector<Pose> estimated = readPoses(argv[2]), truth = readPoses(argv[3]);
    const double elevation = (argc == 6 ? std::strtod(argv[5], nullptr) : 0.22) * M_PI / 180.0;
    std::ifstream log(argv[4]);
    std::string line;
    while (std::getline(log, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        int i, j, accepted;
        double value;
        std::string reason;
        fields >> i >> j >> value >> accepted >> reason;
        for (int k = 0; k < 7; ++k) fields >> value; // the match metrics
        Pose measured = Pose::Identity();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) fields >> measured.matrix()(r, c);
        }
        if (!accepted) continue;

        std::vector<Eigen::Vector3d> target;
        for (int k = std::max(0, i - 4); k <= std::min<int>(estimated.size() - 1, i + 4); k += 2) {
            const Pose rel = estimated[i].inverse() * estimated[k];
            for (const Eigen::Vector3d& p : loadScan(dir, k, elevation)) target.push_back(rel * p);
        }
        MapManager map(1);
        map.addScan(target);
        const std::vector<Eigen::Vector3d> source = structurePoints(loadScan(dir, j, elevation));

        const Pose gt = truth[i].inverse() * truth[j];
        Pose gtHorizontal = measured;
        gtHorizontal.linear() = Eigen::AngleAxisd(yawOf(gt.linear()) - yawOf(measured.linear()), Eigen::Vector3d::UnitZ()).toRotationMatrix() * measured.linear();
        gtHorizontal.translation().head<2>() = gt.translation().head<2>();
        double overlap[3];
        int n = 0;
        for (const Pose& pose : {measured, gtHorizontal, gt}) {
            int hits = 0;
            for (const Eigen::Vector3d& p : source) hits += map.hasCloseNeighbor(pose * p, 0.3);
            overlap[n++] = double(hits) / source.size();
        }
        const double shift = (gt.translation() - measured.translation()).head<2>().norm();
        const double turn = std::abs(std::remainder(yawOf(gt.linear()) - yawOf(measured.linear()), 2 * M_PI)) * 180 / M_PI;
        std::printf("%d %d %.3f %.3f %.3f %.3f %.3f\n", i, j, overlap[0], overlap[1], overlap[2], shift, turn);
    }
}
