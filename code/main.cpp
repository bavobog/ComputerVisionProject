#include "FeatureExtractor.h"
#include "ImlsMatcher.h"
#include "KittiLoader.h"
#include "MapManager.h"
#include "SmallObjectRemoval.h"
#include "Transforms.h"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const int kMapScans = 100; // the paper's n
const int kSamplesPerList = 100; // the paper's s
const unsigned kRandomSamplingSeed = 1; // --random-sampling is the same on every run
const double kOutlierRadius = 0.20;
const double kFirstStepRadius = 1.0; // about one city-speed step between two 10 Hz scans
const double kClusterRadius = 0.5; // m, small-object clustering, as in the paper (section III)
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
    double normals = 0;   // normals and planarity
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

// One scan through the pipeline, for Fig. 2 of the paper and the steps before it, in the vehicle
// frame: every point of rawScan with its stage, then the matcher's samples. labels are
// removeSmallObjects' per-point results for rawScan, and scan is what it kept, in the same order
void saveSamples(const std::string& path, const std::vector<Point3D>& rawScan,
                 const std::vector<GroundDetectionData>& labels, const std::vector<Point3D>& scan,
                 const std::vector<Point3D>& samples) {
    enum Stage { Ground, Kept, SmallObject, Sample };
    std::ofstream file = openOutput(path);
    file << "# x y z stage a2d nx ny nz; stage 0 ground, 1 other kept point, 2 removed small object, 3 sample\n"
         << std::fixed << std::setprecision(3);
    const auto write = [&file](const Point3D& p, Stage stage) {
        file << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << ' ' << stage << ' ' << p.a2d << ' '
             << p.normal.x() << ' ' << p.normal.y() << ' ' << p.normal.z() << '\n';
    };
    if (labels.empty()) { // --no-object-removal: no ground or small-object labels
        for (const Point3D& p : scan) write(p, Kept);
    }
    size_t kept = 0;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i].isSmallObject) write(rawScan[i], SmallObject);
        else write(scan[kept++], labels[i].isGround ? Ground : Kept);
    }
    for (const Point3D& p : samples) write(p, Sample);
}

// arg as an integer of at least 1, or 0 if it is not one
int positiveInt(const char* arg) {
    char* end = nullptr;
    const long value = std::strtol(arg, &end, 10);
    return *end == '\0' && value >= 1 && value <= INT_MAX ? static_cast<int>(value) : 0;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args;
    std::string timesPath, samplesPath;
    int samplesFrame = -1;
    int mapScans = kMapScans, samplesPerList = kSamplesPerList;
    bool objectRemoval = true, randomSampling = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--map-scans" && i + 1 < argc) {
            mapScans = positiveInt(argv[++i]);
        } else if (arg == "--samples-per-list" && i + 1 < argc) {
            samplesPerList = positiveInt(argv[++i]);
        } else if (arg == "--no-object-removal") {
            objectRemoval = false;
        } else if (arg == "--random-sampling") {
            randomSampling = true;
        } else if (arg == "--times" && i + 1 < argc) {
            timesPath = argv[++i];
        } else if (arg == "--samples" && i + 2 < argc) {
            samplesFrame = std::atoi(argv[++i]);
            samplesPath = argv[++i];
        } else {
            args.push_back(arg);
        }
    }
    const int frames = args.size() >= 2 ? std::atoi(args[1].c_str()) : 0;
    if ((args.size() != 3 && args.size() != 4) || (!samplesPath.empty() && (samplesFrame < 1 || samplesFrame >= frames)) ||
        mapScans < 1 || samplesPerList < 1) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <frames> <output poses.txt> [cluster radius m, default "
                  << kClusterRadius << "] [--times <out.csv>] [--samples <frame> <out.txt>]\n"
                  << "       [--map-scans <n>] [--samples-per-list <s>] [--no-object-removal] [--random-sampling]\n"
                  << "  --times              writes each scan's wall time per stage, in seconds\n"
                  << "  --samples            writes one frame's scan by stage (ground, small objects, a2D, normals) and the\n"
                  << "                       matcher's samples, 1 <= frame < frames\n"
                  << "  --map-scans          the map holds the last n scans (paper's n), default " << kMapScans << "\n"
                  << "  --samples-per-list   samples from each of the 9 observability lists (paper's s), default "
                  << kSamplesPerList << "\n"
                  << "  --no-object-removal  matches every point, without ground detection and small-object removal\n"
                  << "  --random-sampling    takes 9 s random points near the map instead of the observability lists\n";
        return 2;
    }
    const std::string sequenceDir = args[0];
    const double clusterRadius = args.size() == 4 ? std::strtod(args[3].c_str(), nullptr) : kClusterRadius;
    if (!(clusterRadius > 0)) {
        std::cerr << "cluster radius must be a positive number of meters, got " << args[3] << "\n";
        return 2;
    }

    const ImlsMatcher matcher;
    MapManager map(mapScans);
    std::mt19937 rng(kRandomSamplingSeed);
    std::vector<Point3D> scan;
    const auto selectSamples = [&](const Eigen::Isometry3d& guess, double r) {
        return randomSampling ? selectRandomSamples(scan, map, guess, 9 * static_cast<size_t>(samplesPerList), r, rng)
                              : selectObservabilitySamples(scan, map, guess, samplesPerList, r);
    };
    std::vector<Eigen::Isometry3d> poses;
    std::future<void> mapUpdate; // the previous scan's map insert overlaps this scan's preprocessing

    SmallObjectRemovalBuffers smallObjectBuffers;
    std::vector<Point3D> rawScan; // the whole scan, small objects included, which section V adds to the map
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
        kittiLoader(sequenceDir + name, scan);
        correctVerticalAngle(scan);
        rawScan = scan;
        time.load = lap(t);
        if (objectRemoval) {
            const ScanPointCloudAdaptor adaptor{scan};
            const ScanKDTree tree(3, adaptor);
            removeSmallObjects(scan, tree, clusterRadius, smallObjectBuffers);
        }
        time.ground = lap(t);
        computeNormalsAndPlanarity(scan);
        time.normals = lap(t);

        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        if (mapUpdate.valid()) mapUpdate.get();
        time.mapWait = lap(t);
        if (frame > 0) {
            if (timesFile.is_open()) writeTimes(timesFile, frame - 1, times[frame - 1]); // its insert is done
            Eigen::Isometry3d guess =
                frame > 1 ? predictNextPose(poses[frame - 2], poses[frame - 1]) : poses[frame - 1];
            t = Clock::now(); // the prediction counts as other
            if (frame == 1) {
                // Frame 1 has no predicted step and the matcher only recovers errors below r,
                // so match with a wide radius first
                ImlsConfig coarse;
                coarse.r = kFirstStepRadius;
                guess = ImlsMatcher(coarse).match(map, selectSamples(guess, kFirstStepRadius), guess);
            }
            const std::vector<Point3D> samples = selectSamples(guess, kOutlierRadius);
            pose = matcher.match(map, samples, guess);
            time.match = lap(t);
            if (frame == samplesFrame) saveSamples(samplesPath, rawScan, smallObjectBuffers.data, scan, samples);
        }
        poses.push_back(pose);
        writePose(posesFile, pose);
        mapUpdate = std::async(std::launch::async, [&map, &time, world = transformScan(rawScan, pose)] {
            const Clock::time_point insertStart = Clock::now();
            map.addScan(world);
            time.mapInsert = std::chrono::duration<double>(Clock::now() - insertStart).count();
        });

        const Eigen::Vector3d position = pose.translation();
        std::printf("%d %.3f %.3f %.3f\n", frame, position.x(), position.y(), position.z());
        std::fflush(stdout);
        time.total = std::chrono::duration<double>(Clock::now() - start).count();
        time.other = time.total - time.load - time.ground - time.normals - time.mapWait - time.match;
        std::fprintf(stderr, "frame %d/%d %.2f s\n", frame, frames, time.total);
    }

    if (mapUpdate.valid()) mapUpdate.get();
    if (frames > 0 && timesFile.is_open()) writeTimes(timesFile, frames - 1, times[frames - 1]);
    return 0;
}
