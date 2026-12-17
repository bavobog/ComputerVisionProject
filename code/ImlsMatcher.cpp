#include "ImlsMatcher.h"

#include <Eigen/Eigenvalues>

#include <cmath>

namespace {

constexpr double kEigenRelTol = 1e-9;

// Degrees of freedom of a rigid motion: 3 rotations, then 3 translations
constexpr int kDof = 6;
using Vector6d = Eigen::Matrix<double, kDof, 1>;
using Matrix6d = Eigen::Matrix<double, kDof, kDof>;

} // namespace

ImlsMatcher::ImlsMatcher(ImlsConfig config) : config_(config) {}

std::optional<SurfaceProjection> ImlsMatcher::projectPoint(
    const MapManager& map,
    const Eigen::Vector3d& query) const
{
    std::vector<Point3D> neighbors;
    return projectPoint(map, query, neighbors);
}

std::optional<SurfaceProjection> ImlsMatcher::projectPoint(
    const MapManager& map,
    const Eigen::Vector3d& query,
    std::vector<Point3D>& neighbors_buf) const
{
    if (config_.h <= 0.0 || config_.r <= 0.0 || map.isEmpty()) {
        return std::nullopt;
    }

    map.queryRadius(query, config_.r, neighbors_buf);
    if (neighbors_buf.size() < 3) { // a plane needs 3 points
        return std::nullopt;
    }

    // Section V: one normal per query, from its map neighbors, shared by all of them. With one
    // normal n, equation 1 is I(x) = n.(x - c) for the kernel-weighted centroid c.
    const double inv_h2 = 1.0 / (config_.h * config_.h);
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d weighted_sum = Eigen::Vector3d::Zero();
    double weight_sum = 0.0;
    for (const Point3D& nb : neighbors_buf) {
        double weight = std::exp(-(query - nb.position).squaredNorm() * inv_h2);
        mean += nb.position;
        weighted_sum += weight * nb.position;
        weight_sum += weight;
    }
    mean /= static_cast<double>(neighbors_buf.size());

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const Point3D& nb : neighbors_buf) {
        Eigen::Vector3d d = nb.position - mean;
        covariance += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> pca(covariance);
    const Eigen::Vector3d normal = pca.eigenvectors().col(0).normalized();

    double distance = normal.dot(query - weighted_sum / weight_sum);
    return SurfaceProjection{query - distance * normal, normal, distance};
}

Eigen::Isometry3d ImlsMatcher::solvePointToPlaneStep(
    const std::vector<Correspondence>& correspondences)
{
    if (correspondences.size() < static_cast<size_t>(kDof)) {
        return Eigen::Isometry3d::Identity();
    }

    // Center source coordinates around their centroid so the 6x6 normal matrix remains
    // well-conditioned even when the vehicle is kilometers from the world origin.
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const Correspondence& c : correspondences) {
        centroid += c.source;
    }
    centroid /= static_cast<double>(correspondences.size());

    Matrix6d AtA = Matrix6d::Zero();
    Vector6d Atb = Vector6d::Zero();

    for (const Correspondence& c : correspondences) {
        Eigen::Vector3d p = c.source - centroid;
        Vector6d a;
        a.head<3>() = p.cross(c.normal);
        a.tail<3>() = c.normal;

        double b = c.normal.dot(c.target - c.source);
        AtA.noalias() += a * a.transpose();
        Atb.noalias() += a * b;
    }

    // Spectral Moore-Penrose pseudoinverse on the 6x6 symmetric PSD normal matrix:
    // solves observable DoFs to full precision while setting unobservable DoFs (e.g.,
    // translation along a featureless corridor) cleanly to zero.
    Eigen::SelfAdjointEigenSolver<Matrix6d> eig(AtA);
    if (eig.info() != Eigen::Success) {
        return Eigen::Isometry3d::Identity();
    }

    const Vector6d& evals = eig.eigenvalues();
    const double max_eval = evals.maxCoeff();
    if (max_eval <= 0.0) {
        return Eigen::Isometry3d::Identity();
    }

    const double cutoff = kEigenRelTol * max_eval;
    Vector6d proj = eig.eigenvectors().transpose() * Atb;
    Vector6d scaled = Vector6d::Zero();
    for (int i = 0; i < kDof; ++i) {
        if (evals(i) > cutoff) {
            scaled(i) = proj(i) / evals(i);
        }
    }
    Vector6d xi = eig.eigenvectors() * scaled;

    Eigen::Vector3d omega = xi.head<3>();
    Eigen::Vector3d dt_centered = xi.tail<3>();

    Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
    double angle = omega.norm();
    if (angle > 0.0) {
        dR = Eigen::AngleAxisd(angle, omega / angle).toRotationMatrix();
    }

    Eigen::Isometry3d step = Eigen::Isometry3d::Identity();
    step.linear() = dR;
    step.translation() = dt_centered + centroid - dR * centroid;
    return step;
}

MatchResult ImlsMatcher::match(
    const MapManager& map,
    const std::vector<Point3D>& samples,
    const Eigen::Isometry3d& initial_pose) const
{
    MatchResult result;
    result.pose = initial_pose;

    if (map.isEmpty() || samples.size() < config_.min_correspondences || config_.max_iterations <= 0) {
        return result;
    }

    std::vector<std::optional<Correspondence>> slots(samples.size());
    std::vector<Correspondence> correspondences;
    correspondences.reserve(samples.size());

    const bool early_stop_enabled =
        config_.rotation_epsilon > 0.0 || config_.translation_epsilon > 0.0;

    for (int it = 0; it < config_.max_iterations; ++it) {
        #pragma omp parallel
        {
            std::vector<Point3D> neighbors_buf;
            #pragma omp for schedule(static)
            for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
                Eigen::Vector3d x = result.pose * samples[i].position;
                if (auto proj = projectPoint(map, x, neighbors_buf)) {
                    slots[i] = Correspondence{x, proj->point, proj->normal};
                } else {
                    slots[i].reset();
                }
            }
        }

        // Compact in index order for deterministic normal-equation accumulation.
        correspondences.clear();
        double sum_sq_dist = 0.0;
        for (const auto& slot : slots) {
            if (!slot) continue;
            double d = slot->normal.dot(slot->target - slot->source);
            sum_sq_dist += d * d;
            correspondences.push_back(*slot);
        }

        result.correspondences = correspondences.size();
        result.rms_distance =
            correspondences.empty() ? 0.0 : std::sqrt(sum_sq_dist / correspondences.size());

        if (correspondences.size() < config_.min_correspondences) {
            break;
        }

        Eigen::Isometry3d step = solvePointToPlaneStep(correspondences);
        Eigen::Isometry3d next_pose = step * result.pose;
        next_pose.linear() = Eigen::Quaterniond(next_pose.linear()).normalized().toRotationMatrix();

        double rot_delta = Eigen::AngleAxisd(step.linear()).angle();
        double trans_delta = (next_pose.translation() - result.pose.translation()).norm();

        result.pose = next_pose;
        result.iterations = it + 1;

        if (early_stop_enabled &&
            rot_delta < config_.rotation_epsilon &&
            trans_delta < config_.translation_epsilon) {
            result.converged = true;
            break;
        }
    }

    return result;
}
