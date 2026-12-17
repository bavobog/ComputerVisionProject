#include "code/FeatureExtractor.h"
#include "code/ImlsMatcher.h"
#include "code/MapManager.h"
#include "code/PointCloud.h"
#include "code/PointCloudAdaptor.h"
#include "code/SmallObjectRemoval.h"

#include <chrono>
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

using Clock = std::chrono::steady_clock;

// Seconds since t, and moves t to now
double lap(Clock::time_point& t) {
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - t).count();
    t = now;
    return seconds;
}

// Wall time of one scan's stages in seconds, one row of the --times CSV. mapInsert runs on its own
// thread while the next scan loads, so it is not part of total; a slow insert shows up as that
// scan's mapWait
struct ScanTimes {
    double load = 0;      // reading the scan and correctVerticalAngle
    double ground = 0;    // KD-tree build, ground detection and small-object removal
    double normals = 0;   // copy into Point3D, normals and planarity
    double mapWait = 0;   // waiting for the previous scan's map insert
    double match = 0;     // sample selection and IMLS matching
    double mapInsert = 0; // MapManager::addScan
    double other = 0;     // the rest of total: the pose prediction, transformScan, printing
    double total = 0;
};

std::ofstream openOutput(const std::string& path) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    return file;
}

// Rows and poses are flushed as they are written, so a killed run keeps its finished frames
void writeTimes(std::ofstream& file, int frame, const ScanTimes& t) {
    file << frame << ',' << t.load << ',' << t.ground << ',' << t.normals << ',' << t.mapWait << ',' << t.match << ','
         << t.mapInsert << ',' << t.other << ',' << t.total << std::endl;
}

void writePose(std::ofstream& file, const Eigen::Isometry3d& pose) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) file << pose.matrix()(r, c) << (r == 2 && c == 3 ? '\n' : ' ');
    }
    file.flush();
}

// Fig. 2 of the paper: the scan after small-object removal (sample 0), then the samples the matcher
// uses (sample 1), both in the vehicle frame
void saveSamples(const std::string& path, const std::vector<Point3D>& scan, const std::vector<Point3D>& samples) {
    std::ofstream file = openOutput(path);
    file << "# x y z sample\n" << std::fixed << std::setprecision(3);
    for (const Point3D& p : scan) file << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << " 0\n";
    for (const Point3D& p : samples) file << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << " 1\n";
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

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args;
    std::string timesPath, samplesPath;
    int samplesFrame = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--times" && i + 1 < argc) {
            timesPath = argv[++i];
        } else if (arg == "--samples" && i + 2 < argc) {
            samplesFrame = std::atoi(argv[++i]);
            samplesPath = argv[++i];
        } else {
            args.push_back(arg);
        }
    }
    const int frames = args.size() >= 2 ? std::atoi(args[1].c_str()) : 0;
    if ((args.size() != 3 && args.size() != 4) || (!samplesPath.empty() && (samplesFrame < 1 || samplesFrame >= frames))) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <frames> <output poses.txt> [cluster radius m, default "
                  << kClusterRadius << "] [--times <out.csv>] [--samples <frame> <out.txt>]\n"
                  << "  --times    writes each scan's wall time per stage, in seconds\n"
                  << "  --samples  writes the scan and the matcher's samples at one frame, 1 <= frame < frames\n";
        return 2;
    }
    const std::string sequenceDir = args[0];
    const float clusterRadius = args.size() == 4 ? std::strtof(args[3].c_str(), nullptr) : kClusterRadius;
    if (!(clusterRadius > 0)) {
        std::cerr << "cluster radius must be a positive number of meters, got " << args[3] << "\n";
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
    std::vector<ScanTimes> times(frames); // never resized, so each map insert can write its own row
    std::ofstream posesFile = openOutput(args[2]);
    posesFile << std::setprecision(9);
    std::ofstream timesFile;
    if (!timesPath.empty()) {
        timesFile = openOutput(timesPath);
        timesFile << "frame,load_s,ground_s,normals_s,map_wait_s,match_s,map_insert_s,other_s,total_s\n"
                  << std::fixed << std::setprecision(6);
    }

    for (int frame = 0; frame < frames; ++frame) {
        ScanTimes& time = times[frame];
        const Clock::time_point start = Clock::now();
        Clock::time_point t = start;
        char name[32];
        std::snprintf(name, sizeof name, "/velodyne/%06d.bin", frame);
        path.assign(sequenceDir).append(name);
        kittiLoader(path, cloud);
        correctVerticalAngle(cloud);
        time.load = lap(t);
        tree.buildIndex();
        removeSmallObjects(cloud, tree, clusterRadius, smallObjectBuffers);
        time.ground = lap(t);
        toPoints(cloud, scan);
        extractor.computeNormalsAndPlanarity(scan);
        time.normals = lap(t);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (mapUpdate.valid()) mapUpdate.get();
        time.mapWait = lap(t);
        if (frame > 0 && timesFile.is_open()) writeTimes(timesFile, frame - 1, times[frame - 1]); // its insert is done
        if (frame > 0) {
            Eigen::Isometry3d guess =
                frame > 1 ? predictNextPose(poses[frame - 2], poses[frame - 1]) : poses[frame - 1];
            t = Clock::now(); // the prediction counts as other
            if (frame == 1) {
                // Frame 1 has no predicted step and the matcher only recovers errors below r,
                // so match with a wide radius first
                ImlsConfig coarse;
                coarse.r = kFirstStepRadius;
                const FeatureExtractor coarseExtractor(kSamplesPerList, kFirstStepRadius);
                guess = ImlsMatcher(coarse).match(map, coarseExtractor.selectObservabilitySamples(scan, map, guess), guess).pose;
            }
            const std::vector<Point3D> samples = extractor.selectObservabilitySamples(scan, map, guess);
            pose = matcher.match(map, samples, guess).pose;
            time.match = lap(t);
            if (frame == samplesFrame) saveSamples(samplesPath, scan, samples);
        }
        poses.push_back(pose);
        writePose(posesFile, pose);
        mapUpdate = std::async(std::launch::async, [&map, &time, world = transformScan(scan, pose)] {
            const Clock::time_point insertStart = Clock::now();
            map.addScan(world);
            time.mapInsert = std::chrono::duration<double>(Clock::now() - insertStart).count();
        });

        const Eigen::Vector3d position = pose.translation();
        std::printf("%d %.3f %.3f %.3f\n", frame, position.x(), position.y(), position.z());
        std::fflush(stdout);
        time.total = std::chrono::duration<double>(Clock::now() - start).count();
        time.other = time.total - time.load - time.ground - time.normals - time.mapWait - time.match;
        std::fprintf(stderr, "frame %d/%d %.2f s\n", frame, frames, time.total); // stdout is full of ground detection logs
    }

    if (mapUpdate.valid()) mapUpdate.get();
    if (frames > 0 && timesFile.is_open()) writeTimes(timesFile, frames - 1, times[frames - 1]);
    return 0;
}
