#include "code/KittiPoses.h"

#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {

std::ifstream openForReading(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    return file;
}

bool readRow3x4(std::istream& in, Eigen::Isometry3d& pose) {
    pose.setIdentity();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            if (!(in >> pose.matrix()(r, c))) return false;
    return true;
}

} // namespace

std::vector<Eigen::Isometry3d> loadKittiPoses(const std::string& path) {
    std::ifstream file = openForReading(path);
    std::vector<Eigen::Isometry3d> poses;
    Eigen::Isometry3d pose;
    while (readRow3x4(file, pose)) poses.push_back(pose);
    return poses;
}

void saveKittiPoses(const std::string& path, const std::vector<Eigen::Isometry3d>& poses) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    file << std::setprecision(9);
    for (const Eigen::Isometry3d& pose : poses)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                file << pose.matrix()(r, c) << (r == 2 && c == 3 ? '\n' : ' ');
}

Eigen::Isometry3d loadKittiCalibTr(const std::string& path) {
    std::ifstream file = openForReading(path);
    Eigen::Isometry3d tr = Eigen::Isometry3d::Identity();
    std::string key;
    while (file >> key && key != "Tr:") file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    if (!readRow3x4(file, tr)) throw std::runtime_error("no Tr line in " + path);
    return tr;
}

std::vector<Eigen::Isometry3d> kittiCameraToVelodyne(
    const std::vector<Eigen::Isometry3d>& cameraPoses,
    const Eigen::Isometry3d& tr)
{
    const Eigen::Isometry3d trInverse = tr.inverse();
    std::vector<Eigen::Isometry3d> velodynePoses;
    velodynePoses.reserve(cameraPoses.size());
    for (const Eigen::Isometry3d& camera : cameraPoses) velodynePoses.push_back(trInverse * camera * tr);
    return velodynePoses;
}
