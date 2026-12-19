// Runs after slam on its poses of a KITTI sequence: closes the loops the sequence drives.
#include "LoopClosure.h"
#include "PoseGraph.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// One 3x4 pose per line, as slam writes them
std::vector<Eigen::Isometry3d> readPoses(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<Eigen::Isometry3d> poses;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    while (file >> pose.matrix()(0, 0)) {
        for (int k = 1; k < 12; ++k) file >> pose.matrix()(k / 4, k % 4);
        poses.push_back(pose);
    }
    return poses;
}

void writePoses(const std::string& path, const std::vector<Eigen::Isometry3d>& poses) {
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
        std::cerr << "usage: " << argv[0] << " <sequence dir> <poses.txt from slam> <output poses.txt>\n"
                  << "  the two poses files may be the same file\n";
        return 2;
    }
    const std::vector<Eigen::Isometry3d> poses = readPoses(argv[2]);
    const std::vector<LoopEdge> loops = findLoops(argv[1], poses);
    std::fprintf(stderr, "%zu loops closed\n", loops.size());
    writePoses(argv[3], optimizePoseGraph(poses, loops));
    return 0;
}
