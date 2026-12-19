#include "PoseGraph.h"

#include <Eigen/Sparse>

#include <algorithm>

namespace {

const double kOdometrySigmaT = 0.01; // m per m of step
const double kOdometrySigmaR = 2e-4; // rad per m of step
const double kLoopSigmaT = 0.05;     // m
const double kLoopSigmaR = 1e-3;     // rad
const double kLoopCauchy = 3.0;      // Cauchy kernel scale on a loop's whitened residual
const int kIterations = 30;

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

struct Edge {
    int i, j;
    Eigen::Isometry3d measured; // T_i^-1 T_j
    Matrix6d information;
    bool robust;
};

Eigen::Matrix3d hat(const Eigen::Vector3d& w) {
    Eigen::Matrix3d m;
    m << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0;
    return m;
}

Matrix6d diagonalInformation(double sigma_t, double sigma_r) {
    Matrix6d info = Matrix6d::Zero();
    info.diagonal() << Eigen::Vector3d::Constant(1 / (sigma_t * sigma_t)), Eigen::Vector3d::Constant(1 / (sigma_r * sigma_r));
    return info;
}

// (translation, rotation vector) of measured^-1 T_i^-1 T_j
Vector6d residual(const Edge& e, const std::vector<Eigen::Isometry3d>& T) {
    const Eigen::Isometry3d E = e.measured.inverse() * T[e.i].inverse() * T[e.j];
    const Eigen::AngleAxisd aa(E.linear());
    Vector6d r;
    r << E.translation(), aa.angle() * aa.axis();
    return r;
}

} // namespace

std::vector<Eigen::Isometry3d> optimizePoseGraph(const std::vector<Eigen::Isometry3d>& poses,
                                                 const std::vector<LoopEdge>& loops) {
    std::vector<Eigen::Isometry3d> T = poses;
    std::vector<Edge> edges;
    for (size_t k = 1; k < T.size(); ++k) {
        const Eigen::Isometry3d step = T[k - 1].inverse() * T[k];
        const double length = std::max(step.translation().norm(), 0.1);
        edges.push_back({int(k - 1), int(k), step,
                         diagonalInformation(kOdometrySigmaT * length, kOdometrySigmaR * length), false});
    }
    for (const LoopEdge& loop : loops) {
        edges.push_back({loop.i, loop.j, loop.relative, diagonalInformation(kLoopSigmaT, kLoopSigmaR), true});
    }

    // Right perturbation T <- T * (Exp(phi), rho). Near E = I the residual's Jacobian is I for
    // node j and -Ad(T_j^-1 T_i) for node i, Ad(R, t) = [[R, hat(t) R], [0, R]].
    const int n = static_cast<int>(T.size()), N = 6 * n;
    std::vector<Eigen::Triplet<double>> triplets;
    for (int it = 0; it < kIterations; ++it) {
        triplets.clear();
        Eigen::VectorXd b = Eigen::VectorXd::Zero(N);
        for (const Edge& e : edges) {
            const Vector6d r = residual(e, T);
            double weight = 1;
            if (e.robust) weight = 1 / (1 + r.dot(e.information * r) / (kLoopCauchy * kLoopCauchy));
            const Matrix6d info = weight * e.information;
            const Eigen::Isometry3d ji = T[e.j].inverse() * T[e.i];
            Matrix6d Ji = Matrix6d::Zero();
            Ji.topLeftCorner<3, 3>() = -ji.linear();
            Ji.topRightCorner<3, 3>() = -hat(ji.translation()) * ji.linear();
            Ji.bottomRightCorner<3, 3>() = -ji.linear();
            const Matrix6d Hii = Ji.transpose() * info * Ji, Hij = Ji.transpose() * info;
            for (int a = 0; a < 6; ++a) {
                for (int c = 0; c < 6; ++c) {
                    triplets.emplace_back(6 * e.i + a, 6 * e.i + c, Hii(a, c));
                    triplets.emplace_back(6 * e.j + a, 6 * e.j + c, info(a, c));
                    triplets.emplace_back(6 * e.i + a, 6 * e.j + c, Hij(a, c));
                    triplets.emplace_back(6 * e.j + c, 6 * e.i + a, Hij(a, c));
                }
            }
            b.segment<6>(6 * e.i) -= Ji.transpose() * info * r;
            b.segment<6>(6 * e.j) -= info * r;
        }
        for (int a = 0; a < 6; ++a) triplets.emplace_back(a, a, 1e12); // frame 0 fixed
        Eigen::SparseMatrix<double> H(N, N);
        H.setFromTriplets(triplets.begin(), triplets.end());
        const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(H);
        const Eigen::VectorXd dx = solver.solve(b);
        for (int k = 0; k < n; ++k) {
            const Eigen::Vector3d phi = dx.segment<3>(6 * k + 3);
            Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
            if (phi.norm() > 0) delta.linear() = Eigen::AngleAxisd(phi.norm(), phi.normalized()).toRotationMatrix();
            delta.translation() = dx.segment<3>(6 * k);
            T[k] = T[k] * delta;
            T[k].linear() = Eigen::Quaterniond(T[k].linear()).normalized().toRotationMatrix();
        }
        if (dx.norm() < 1e-6) break;
    }
    return T;
}
