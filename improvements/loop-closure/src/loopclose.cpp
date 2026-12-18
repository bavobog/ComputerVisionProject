// Offline loop closure: reads a sequence and the poses slam wrote for it (Velodyne frame, one 3x4 per
// line), finds and verifies loops from the scans alone, and writes the pose-graph optimized poses.
#include "LoopClosure.h"
#include "PoseGraph.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<Eigen::Isometry3d> readPoses(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<Eigen::Isometry3d> poses;
    double v[12];
    while (file >> v[0]) {
        for (int k = 1; k < 12; ++k) file >> v[k];
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) pose.matrix()(r, c) = v[4 * r + c];
        }
        poses.push_back(pose);
    }
    return poses;
}

void writeMatrix(std::ostream& out, const Eigen::Isometry3d& pose) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) out << pose.matrix()(r, c) << (r == 2 && c == 3 ? "" : " ");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string logPath;
    double elevationDeg = 0.22; // the paper's KITTI correction (section VI-B), as on main
    std::vector<std::string> args;
    for (int k = 1; k < argc; ++k) {
        const std::string arg = argv[k];
        if (arg == "--log" && k + 1 < argc) logPath = argv[++k];
        else if (arg == "--elevation" && k + 1 < argc) elevationDeg = std::strtod(argv[++k], nullptr);
        else args.push_back(arg);
    }
    if (args.size() != 3) {
        std::cerr << "usage: " << argv[0] << " <sequence dir> <poses.txt> <out poses.txt> [--log <loops.txt>] [--elevation <deg>]\n"
                  << "  --log        writes every loop candidate: i j path accepted reason metrics T_i^-1 T_j (3x4)\n"
                  << "  --elevation  the vertical angle correction slam applied to the scans, default 0.22\n";
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::vector<Eigen::Isometry3d> poses = readPoses(args[1]);
    const std::vector<double> path = pathLengths(poses);
    const LoopConfig config;
    ScanStore scans(args[0], elevationDeg * M_PI / 180.0, 200);

    const std::vector<LoopCandidate> candidates = findCandidates(poses, path, config);
    std::vector<LoopMatch> matches;
    for (const LoopCandidate& c : candidates) {
        matches.push_back(matchCandidate(c, poses, path, scans, config));
        const LoopMatch& m = matches.back();
        std::fprintf(stderr, "%d %d path %.0f ratio %.2f overlap %.2f constraint %.3f shift %.2f/%.2f settle %.3f %s\n", c.i, c.j,
                     c.path, m.peak_ratio, m.overlap, m.constraint, m.refine_shift, m.refine_turn, m.settle, m.reject ? m.reject : "ok");
    }
    requireSupport(matches, poses, path, config);

    std::vector<LoopEdge> loops;
    for (const LoopMatch& m : matches) {
        if (!m.reject) loops.push_back({m.candidate.i, m.candidate.j, m.relative});
    }
    const std::vector<Eigen::Isometry3d> optimized = optimizePoseGraph(poses, loops);

    std::ofstream out(args[2]);
    out << std::setprecision(9);
    for (const Eigen::Isometry3d& pose : optimized) writeMatrix(out, pose), out << '\n';
    if (!logPath.empty()) {
        std::ofstream log(logPath);
        log << "# i j path accepted reason peak_ratio overlap constraint refine_shift refine_turn settle support T_i^-1T_j(3x4)\n"
            << std::setprecision(9);
        for (const LoopMatch& m : matches) {
            log << m.candidate.i << ' ' << m.candidate.j << ' ' << m.candidate.path << ' ' << !m.reject << ' '
                << (m.reject ? m.reject : "ok") << ' ' << m.peak_ratio << ' ' << m.overlap
                << ' ' << m.constraint << ' ' << m.refine_shift << ' ' << m.refine_turn << ' ' << m.settle << ' ' << m.support << ' ';
            writeMatrix(log, m.relative);
            log << '\n';
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "%zu candidates, %zu loops accepted, %.1f s\n", candidates.size(), loops.size(), seconds);
    return 0;
}
