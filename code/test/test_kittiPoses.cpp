#include "code/KittiPoses.h"
#include "code/test/check.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void writeText(const fs::path& path, const std::string& text) {
    std::ofstream(path) << text;
}

void testLoadAndSavePoses(const fs::path& dir) {
    const fs::path poses = dir / "poses.txt";
    writeText(poses, "1 0 0 0.5 0 1 0 -1 0 0 1 2\n"
                     "0 -1 0 1e-3 1 0 0 0 0 0 1 3.25\n");

    std::vector<Eigen::Isometry3d> loaded = loadKittiPoses(poses.string());
    CHECK(loaded.size() == 2);
    if (loaded.size() != 2) return;
    CHECK(loaded[0].translation() == Eigen::Vector3d(0.5, -1, 2));
    CHECK(loaded[1](0, 1) == -1 && loaded[1](1, 0) == 1 && loaded[1](2, 2) == 1);
    CHECK(std::fabs(loaded[1](0, 3) - 1e-3) < 1e-15 && loaded[1](2, 3) == 3.25);

    saveKittiPoses(poses.string(), loaded);
    std::vector<Eigen::Isometry3d> again = loadKittiPoses(poses.string());
    CHECK(again.size() == 2 && again[1].isApprox(loaded[1], 1e-12));
}

void testCalibAndCameraToVelodyne(const fs::path& dir) {
    const fs::path calib = dir / "calib.txt";
    writeText(calib, "P0: 1 2 3 4 5 6 7 8 9 10 11 12\n"
                     "Tr: 0 -1 0 -0.01 0 0 -1 -0.07 1 0 0 -0.27\n");

    Eigen::Isometry3d tr = loadKittiCalibTr(calib.string());
    CHECK(tr(0, 1) == -1 && tr(1, 2) == -1 && tr(2, 0) == 1);
    CHECK(tr.translation() == Eigen::Vector3d(-0.01, -0.07, -0.27));

    Eigen::Isometry3d velodyne(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()));
    velodyne.translation() << 2, 1, 0;
    std::vector<Eigen::Isometry3d> camera = {tr * velodyne * tr.inverse()};
    CHECK(kittiCameraToVelodyne(camera, tr)[0].isApprox(velodyne, 1e-12));
}

void testErrors(const fs::path& dir) {
    bool threw = false;
    try {
        loadKittiPoses((dir / "missing.txt").string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);

    const fs::path noTr = dir / "no_tr.txt";
    writeText(noTr, "P0: 1 2 3 4 5 6 7 8 9 10 11 12\n");
    threw = false;
    try {
        loadKittiCalibTr(noTr.string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "imls_test_kittiPoses";
    fs::create_directories(dir);

    testLoadAndSavePoses(dir);
    testCalibAndCameraToVelodyne(dir);
    testErrors(dir);

    fs::remove_all(dir);
    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
