// optimizePoseGraph on a 400 m square driven twice: odometry with a yaw-rate bias drifts, loop edges
// with the true relative poses pull it back, and a wrong loop edge must not drag the trajectory far.
#include "PoseGraph.h"
#include "check.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

// 1 m steps around a 100 m square, a 90 deg turn at each corner
std::vector<Eigen::Isometry3d> square(double yaw_bias_per_m) {
    std::vector<Eigen::Isometry3d> poses{Eigen::Isometry3d::Identity()};
    for (int lap = 0; lap < 2; ++lap) {
        for (int k = 1; k <= 400; ++k) {
            Eigen::Isometry3d step = Eigen::Isometry3d::Identity();
            step.translation() = Eigen::Vector3d(1, 0, 0);
            const double turn = k % 100 == 0 ? M_PI / 2 : 0;
            step.linear() = Eigen::AngleAxisd(turn + yaw_bias_per_m, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            poses.push_back(poses.back() * step);
        }
    }
    return poses;
}

double worstError(const std::vector<Eigen::Isometry3d>& a, const std::vector<Eigen::Isometry3d>& b) {
    double worst = 0;
    for (size_t k = 0; k < a.size(); ++k) worst = std::max(worst, (a[k].translation() - b[k].translation()).norm());
    return worst;
}

std::vector<LoopEdge> trueLoops(const std::vector<Eigen::Isometry3d>& truth) {
    std::vector<LoopEdge> loops;
    for (int i = 0; i < 400; i += 20) loops.push_back({i, i + 400, truth[i].inverse() * truth[i + 400]});
    return loops;
}

void testLoopsRemoveDrift() {
    std::cout << "[1] True loop edges pull a drifting second lap back..." << std::endl;
    const std::vector<Eigen::Isometry3d> truth = square(0), drifted = square(2e-4);
    const double before = worstError(truth, drifted);
    const double after = worstError(truth, optimizePoseGraph(drifted, trueLoops(truth)));
    std::cout << "    worst position error " << before << " m -> " << after << " m" << std::endl;
    CHECK(before > 5);
    CHECK(after < 0.5 * before);
}

void testWrongLoopIsDownweighted() {
    std::cout << "[2] One loop edge 20 m off among true ones barely moves the result..." << std::endl;
    const std::vector<Eigen::Isometry3d> truth = square(0), drifted = square(2e-4);
    std::vector<LoopEdge> loops = trueLoops(truth);
    const std::vector<Eigen::Isometry3d> clean = optimizePoseGraph(drifted, loops);
    loops[10].relative.translation() += Eigen::Vector3d(20, 0, 0);
    const double moved = worstError(clean, optimizePoseGraph(drifted, loops));
    std::cout << "    worst shift from the wrong edge " << moved << " m" << std::endl;
    CHECK(moved < 1.0);
}

} // namespace

int main() {
    testLoopsRemoveDrift();
    testWrongLoopIsDownweighted();
    return report();
}
