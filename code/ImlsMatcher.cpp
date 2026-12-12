#include "code/ImlsMatcher.h"

#include <Eigen/Eigenvalues>

#include <omp.h>

#include <cmath>
#include <limits>

namespace {

constexpr double kMinNormalNormSq = 1e-12;
constexpr double kEigenRelTol = 1e-9;
constexpr size_t kNeighborReserve = 4096; // radius-search results per query, at most about 2.3k on KITTI; grows if a query finds more

} // namespace

ImlsMatcher::ImlsMatcher(ImlsConfig config, size_t max_samples)
    : config_(config), thread_scratch_(omp_get_max_threads())
{
    for (ThreadScratch& scratch : thread_scratch_) {
        scratch.neighbors.reserve(kNeighborReserve);
        scratch.indices_dists.reserve(kNeighborReserve);
    }
    slots_.reserve(max_samples);
    correspondences_.reserve(max_samples);
}

std::optional<SurfaceProjection> ImlsMatcher::projectPoint(
    const MapManager& map,
    const Eigen::Vector3d& query) const
{
    std::vector<Point3D> neighbors;
    MapRadiusResults indices_dists;
    return projectPoint(map, query, neighbors, indices_dists);
}

std::optional<SurfaceProjection> ImlsMatcher::projectPoint(
    const MapManager& map,
    const Eigen::Vector3d& query,
    std::vector<Point3D>& neighbors_buf,
    MapRadiusResults& indices_dists_buf) const
{
    if (config_.h <= 0.0 || config_.r <= 0.0 || map.isEmpty()) {
        return std::nullopt;
    }

    map.queryRadius(query, config_.r, neighbors_buf, indices_dists_buf);
    if (neighbors_buf.empty()) {
        return std::nullopt;
    }

    // MapManager::queryRadius does not guarantee distance-sorted output, so find the
    // nearest neighbor with a valid normal explicitly.
    int nearest_idx = -1;
    double best_dist_sq = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < neighbors_buf.size(); ++i) {
        if (neighbors_buf[i].normal.squaredNorm() <= kMinNormalNormSq) continue;
        double dist_sq = (query - neighbors_buf[i].position).squaredNorm();
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            nearest_idx = static_cast<int>(i);
        }
    }
    if (nearest_idx < 0) {
        return std::nullopt;
    }

    const Eigen::Vector3d ref_normal = neighbors_buf[nearest_idx].normal.normalized();
    const double inv_h2 = 1.0 / (config_.h * config_.h);

    double numerator = 0.0;
    double denominator = 0.0;
    for (const Point3D& nb : neighbors_buf) {
        double norm_sq = nb.normal.squaredNorm();
        if (norm_sq <= kMinNormalNormSq) continue;

        Eigen::Vector3d n = nb.normal / std::sqrt(norm_sq);
        // Align neighbor normal sign with the nearest neighbor so unoriented PCA normals
        // from local neighborhoods cannot cancel out in the weighted sum.
        if (n.dot(ref_normal) < 0.0) {
            n = -n;
        }

        Eigen::Vector3d diff = query - nb.position;
        double weight = std::exp(-diff.squaredNorm() * inv_h2);
        numerator += weight * diff.dot(n);
        denominator += weight;
    }

    if (denominator <= 0.0) {
        return std::nullopt;
    }

    double distance = numerator / denominator;
    return SurfaceProjection{query - distance * ref_normal, ref_normal, distance};
}

Eigen::Isometry3d ImlsMatcher::solvePointToPlaneStep(
    const std::vector<Correspondence>& correspondences)
{
    if (correspondences.size() < 6) {
        return Eigen::Isometry3d::Identity();
    }

    // Center source coordinates around their centroid so the 6x6 normal matrix remains
    // well-conditioned even when the vehicle is kilometers from the world origin.
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const Correspondence& c : correspondences) {
        centroid += c.source;
    }
    centroid /= static_cast<double>(correspondences.size());

    Eigen::Matrix<double, 6, 6> AtA = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> Atb = Eigen::Matrix<double, 6, 1>::Zero();

    for (const Correspondence& c : correspondences) {
        Eigen::Vector3d p = c.source - centroid;
        Eigen::Matrix<double, 6, 1> a;
        a.head<3>() = p.cross(c.normal);
        a.tail<3>() = c.normal;

        double b = c.normal.dot(c.target - c.source);
        AtA.noalias() += a * a.transpose();
        Atb.noalias() += a * b;
    }

    // Spectral Moore-Penrose pseudoinverse on the 6x6 symmetric PSD normal matrix:
    // solves observable DoFs to full precision while setting unobservable DoFs (e.g.,
    // translation along a featureless corridor) cleanly to zero.
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(AtA);
    if (eig.info() != Eigen::Success) {
        return Eigen::Isometry3d::Identity();
    }

    const Eigen::Matrix<double, 6, 1>& evals = eig.eigenvalues();
    const double max_eval = evals.maxCoeff();
    if (max_eval <= 0.0) {
        return Eigen::Isometry3d::Identity();
    }

    const double cutoff = kEigenRelTol * max_eval;
    Eigen::Matrix<double, 6, 1> proj = eig.eigenvectors().transpose() * Atb;
    Eigen::Matrix<double, 6, 1> scaled = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i = 0; i < 6; ++i) {
        if (evals(i) > cutoff) {
            scaled(i) = proj(i) / evals(i);
        }
    }
    Eigen::Matrix<double, 6, 1> xi = eig.eigenvectors() * scaled;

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
    const Eigen::Isometry3d& initial_pose)
{
    MatchResult result;
    result.pose = initial_pose;

    if (map.isEmpty() || samples.size() < config_.min_correspondences || config_.max_iterations <= 0) {
        return result;
    }

    slots_.resize(samples.size()); // every slot is written in each iteration before it is read
    correspondences_.reserve(samples.size());
    if (thread_scratch_.size() < static_cast<size_t>(omp_get_max_threads())) {
        thread_scratch_.resize(omp_get_max_threads());
    }

    const bool early_stop_enabled =
        config_.rotation_epsilon > 0.0 || config_.translation_epsilon > 0.0;

    for (int it = 0; it < config_.max_iterations; ++it) {
        #pragma omp parallel
        {
            ThreadScratch& scratch = thread_scratch_[omp_get_thread_num()];
            #pragma omp for schedule(static)
            for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
                Eigen::Vector3d x = result.pose * samples[i].position;
                if (auto proj = projectPoint(map, x, scratch.neighbors, scratch.indices_dists)) {
                    slots_[i] = Correspondence{x, proj->point, proj->normal};
                } else {
                    slots_[i].reset();
                }
            }
        }

        // Compact in index order for deterministic normal-equation accumulation.
        correspondences_.clear();
        double sum_sq_dist = 0.0;
        for (const auto& slot : slots_) {
            if (!slot) continue;
            double d = slot->normal.dot(slot->target - slot->source);
            sum_sq_dist += d * d;
            correspondences_.push_back(*slot);
        }

        result.correspondences = correspondences_.size();
        result.rms_distance =
            correspondences_.empty() ? 0.0 : std::sqrt(sum_sq_dist / correspondences_.size());

        if (correspondences_.size() < config_.min_correspondences) {
            break;
        }

        Eigen::Isometry3d step = solvePointToPlaneStep(correspondences_);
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

std::vector<Point3D> transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose)
{
    std::vector<Point3D> out;
    transformScan(scan, pose, out);
    return out;
}

void transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose,
    std::vector<Point3D>& out)
{
    out.clear();
    out.reserve(scan.size());
    const Eigen::Matrix3d R = pose.linear();
    for (const Point3D& pt : scan) {
        Point3D transformed;
        transformed.position = pose * pt.position;
        transformed.normal = R * pt.normal;
        transformed.a2d = pt.a2d;
        out.push_back(transformed);
    }
}

Eigen::Isometry3d predictNextPose(
    const Eigen::Isometry3d& prev_prev_pose,
    const Eigen::Isometry3d& prev_pose)
{
    Eigen::Isometry3d pred = prev_pose * (prev_prev_pose.inverse() * prev_pose);
    pred.linear() = Eigen::Quaterniond(pred.linear()).normalized().toRotationMatrix();
    return pred;
}
