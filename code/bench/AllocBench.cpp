#include "code/FeatureExtractor.h"
#include "code/ImlsMatcher.h"
#include "code/KittiPoses.h"
#include "code/MapManager.h"
#include "code/bench/AllocCounter.h"
#include "taskA/PointCloud.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;

namespace {

struct Options {
    fs::path seqDir;
    int firstFrame = 0;
    int endFrame = 0;
    int maxScans = 100;
    std::optional<fs::path> dumpDir;
};

[[noreturn]] void usage(const char* message) {
    std::cerr << message << "\n"
              << "usage: allocBench <seqDir> <frames> [--max-scans N] [--dump DIR]\n"
              << "  Prints a TSV row per frame and stage: operator new calls, bytes, wall ms, peak RSS.\n"
              << "  Ground-truth velodyne poses stand in for ICP, so the map is the same on every run.\n"
              << "  <frames>  \"N\" for 0:N, or \"lo:hi\"\n"
              << "  --dump    writes NNNNNN.points.bin (the loader's tPoint records) and\n"
              << "            NNNNNN.normals.bin (normal xyz and a2d per point, as doubles)\n";
    std::exit(2);
}

Options parseOptions(int argc, char** argv) {
    if (argc < 3) usage("missing arguments");
    Options options;
    options.seqDir = argv[1];
    const std::string frames = argv[2];
    const size_t colon = frames.find(':');
    if (colon == std::string::npos) {
        options.endFrame = std::stoi(frames);
    } else {
        options.firstFrame = std::stoi(frames.substr(0, colon));
        options.endFrame = std::stoi(frames.substr(colon + 1));
    }
    if (options.firstFrame < 0 || options.endFrame <= options.firstFrame) usage("empty frame range");
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--max-scans" && i + 1 < argc) {
            options.maxScans = std::stoi(argv[++i]);
        } else if (arg == "--dump" && i + 1 < argc) {
            options.dumpDir = argv[++i];
        } else {
            usage(("unknown argument " + arg).c_str());
        }
    }
    return options;
}

long peakRssKb() {
#ifdef _WIN32
    return -1;
#else
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss / 1024;  // bytes on macOS
#else
    return usage.ru_maxrss;  // kilobytes on Linux
#endif
#endif
}

std::string frameName(int frame) {
    char name[16];
    std::snprintf(name, sizeof name, "%06d", frame);
    return name;
}

template <class Fn>
auto measure(int frame, const char* stage, Fn&& fn) {
    const AllocSnapshot before = allocSnapshot();
    const auto start = std::chrono::steady_clock::now();
    auto finish = [&] {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const AllocSnapshot used = allocSnapshot() - before;
        std::printf("%d\t%s\t%llu\t%llu\t%.3f\t%ld\n", frame, stage, static_cast<unsigned long long>(used.count),
                    static_cast<unsigned long long>(used.bytes), ms, peakRssKb());
    };
    if constexpr (std::is_void_v<decltype(fn())>) {
        fn();
        finish();
    } else {
        auto result = fn();
        finish();
        return result;
    }
}

void writeBinary(const fs::path& path, const void* data, size_t bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!file) {
        std::cerr << "cannot write " << path << "\n";
        std::exit(1);
    }
}

void dumpFrame(const fs::path& dir, int frame, const PointCloud& cloud, const std::vector<Point3D>& points) {
    const std::string name = frameName(frame);
    writeBinary(dir / (name + ".points.bin"), cloud.points.data(), cloud.points.size() * sizeof(tPoint));
    std::vector<double> normals;
    normals.reserve(points.size() * 4);
    for (const Point3D& p : points) normals.insert(normals.end(), {p.normal.x(), p.normal.y(), p.normal.z(), p.a2d});
    writeBinary(dir / (name + ".normals.bin"), normals.data(), normals.size() * sizeof(double));
}

} // namespace

int main(int argc, char** argv) {
    const Options options = parseOptions(argc, argv);
    if (options.dumpDir) fs::create_directories(*options.dumpDir);

    const std::vector<Eigen::Isometry3d> groundTruthPoses = kittiCameraToVelodyne(
        loadKittiPoses((options.seqDir / "poses.txt").string()),
        loadKittiCalibTr((options.seqDir / "calib.txt").string()));
    if (static_cast<int>(groundTruthPoses.size()) < options.endFrame) usage("poses.txt has fewer poses than frames");

    const FeatureExtractor extractor(100, 0.20);
    const ImlsMatcher matcher;
    MapManager map(options.maxScans);

    std::printf("frame\tstage\tallocs\tbytes\tms\tpeak_rss_kb\n");
    for (int frame = options.firstFrame; frame < options.endFrame; ++frame) {
        const std::string bin = (options.seqDir / "velodyne" / (frameName(frame) + ".bin")).string();
        const Eigen::Isometry3d& pose = groundTruthPoses[frame];

        PointCloud cloud = measure(frame, "load", [&] { return kittiLoader(bin); });
        std::vector<Point3D> points = measure(frame, "convert", [&] {
            std::vector<Point3D> converted;
            converted.reserve(cloud.points.size());
            for (const tPoint& p : cloud.points) {
                Point3D point;
                point.position = Eigen::Vector3d(p.x, p.y, p.z);
                point.normal = Eigen::Vector3d::Zero();
                point.a2d = 0.0;
                converted.push_back(point);
            }
            return converted;
        });
        measure(frame, "normals", [&] { FeatureExtractor::computeNormalsAndPlanarity(points); });
        std::vector<Point3D> samples = measure(frame, "sample", [&] { return extractor.selectObservabilitySamples(points, map); });
        MatchResult match = measure(frame, "match", [&] { return matcher.match(map, samples, pose); });
        std::vector<Point3D> world = measure(frame, "transform", [&] { return transformScan(points, pose); });
        measure(frame, "addScan", [&] { map.addScan(world); });

        if (options.dumpDir) dumpFrame(*options.dumpDir, frame, cloud, points);
        std::fflush(stdout);
        std::cerr << "frame " << frame << ": " << points.size() << " points, " << samples.size() << " samples, match "
                  << match.iterations << " iterations " << match.correspondences << " correspondences, map "
                  << map.totalPoints() << " points\n";
    }

    const AllocSnapshot total = allocSnapshot();
    std::cerr << "process total: " << total.count << " operator new calls, " << total.bytes << " bytes, peak RSS "
              << peakRssKb() << " kB\n";
    return 0;
}
