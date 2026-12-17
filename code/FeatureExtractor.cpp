#include "FeatureExtractor.h"
#include "MapManager.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

FeatureExtractor::FeatureExtractor(size_t s_samples_per_list, double r_outlier_max, size_t max_scan_points)
    : s_samples_(s_samples_per_list), r_max_(r_outlier_max),
      scan_adaptor_(std::make_unique<ScanPointCloudAdaptor>()),
      scan_tree_(std::make_unique<ScanKDTree>(
          3, *scan_adaptor_,
          nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex))) {
    scan_tree_->vAcc_.reserve(max_scan_points);
}

int Neighbourhood::dimension() const {
    if (a1d >= a2d && a1d >= a3d) return 1;
    return a2d >= a3d ? 2 : 3;
}

namespace {

// a1D, a2D, a3D from the covariance eigenvalues in increasing order; false when sigma1 is 0
bool dimensionality(const Eigen::Vector3d& eigenvalues, double& a1d, double& a2d, double& a3d) {
    const double s1 = std::sqrt(std::max(0.0, eigenvalues[2]));
    const double s2 = std::sqrt(std::max(0.0, eigenvalues[1]));
    const double s3 = std::sqrt(std::max(0.0, eigenvalues[0]));
    if (s1 <= 1e-6) return false;
    a1d = (s1 - s2) / s1;
    a2d = (s2 - s3) / s1;
    a3d = s3 / s1;
    return true;
}

double entropy(double a1d, double a2d, double a3d) {
    double e = 0.0;
    for (double a : {a1d, a2d, a3d}) {
        if (a > 0.0) e -= a * std::log(a);
    }
    return e;
}

} // namespace

int twoScanLineSize(const std::vector<Eigen::Vector3d>& by_distance) {
    if (by_distance.empty()) return 0;
    const auto elevation = [](const Eigen::Vector3d& p) { return std::atan2(p.z(), p.head<2>().norm()); };
    const double query = elevation(by_distance.front());
    const double gap = kScanLineGapDeg * EIGEN_PI / 180.0;
    for (size_t n = 1; n < by_distance.size(); ++n) {
        if (std::abs(elevation(by_distance[n]) - query) > gap) return static_cast<int>(n + 1);
    }
    return 0;
}

Neighbourhood selectScale(const std::vector<Eigen::Vector3d>& by_distance, int min_size) {
    // Prefix sums of the offsets from the query point give every candidate's covariance in one pass
    const Eigen::Vector3d origin = by_distance.empty() ? Eigen::Vector3d::Zero() : by_distance.front();
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sum_sq = Eigen::Matrix3d::Zero();

    Neighbourhood best;
    Eigen::Matrix3d best_covariance = Eigen::Matrix3d::Zero();
    double best_entropy = std::numeric_limits<double>::infinity();
    // A min_size above every size that fits leaves the largest one that does
    int largest_fit = 0;
    for (int size : kScaleSizes) {
        if (static_cast<size_t>(size) <= by_distance.size()) largest_fit = size;
    }
    min_size = std::min(min_size, largest_fit);

    size_t n = 0;
    for (int size : kScaleSizes) {
        if (static_cast<size_t>(size) > by_distance.size()) break;
        if (size < min_size) continue;
        for (; n < static_cast<size_t>(size); ++n) {
            const Eigen::Vector3d d = by_distance[n] - origin;
            sum += d;
            sum_sq.noalias() += d * d.transpose();
        }
        const Eigen::Vector3d mean = sum / size;
        const Eigen::Matrix3d covariance = sum_sq / size - mean * mean.transpose();

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(covariance, Eigen::EigenvaluesOnly);
        double a1d, a2d, a3d;
        if (!dimensionality(solver.eigenvalues(), a1d, a2d, a3d)) continue;
        const double e = entropy(a1d, a2d, a3d);
        if (e < best_entropy) {
            best_entropy = e;
            best = {size, a1d, a2d, a3d, Eigen::Vector3d::Zero()};
            best_covariance = covariance;
        }
    }

    if (best.size > 0) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(best_covariance);
        if (solver.info() == Eigen::Success) best.normal = solver.eigenvectors().col(0).normalized();
    }
    return best;
}

void FeatureExtractor::computeNormalsAndPlanarity(std::vector<Point3D>& scan_points) {
    const size_t num_points = scan_points.size();
    if (num_points < static_cast<size_t>(kMinNeighbours)) return;
    const size_t k = std::min(num_points, static_cast<size_t>(kMaxNeighbours));

    scan_adaptor_->pts = &scan_points;
    scan_tree_->buildIndex();

    #pragma omp parallel
    {
        std::vector<uint32_t> neighbor_indices(k);
        std::vector<double> out_dists_sq(k);
        std::vector<Eigen::Vector3d> by_distance(k);

        #pragma omp for nowait
        for (int i = 0; i < static_cast<int>(num_points); ++i) {
            // nanoflann returns the neighbours sorted by distance, the query point first
            scan_tree_->knnSearch(scan_points[i].position.data(), k,
                                  neighbor_indices.data(), out_dists_sq.data());
            for (size_t j = 0; j < k; ++j) by_distance[j] = scan_points[neighbor_indices[j]].position;

            // [12] grows its smallest neighbourhood on line-by-line scans until it holds two scan
            // lines; with none in reach, only the largest size is left
            const int two_lines = twoScanLineSize(by_distance);
            const Neighbourhood neighbourhood = selectScale(by_distance, two_lines > 0 ? two_lines : kMaxNeighbours);
            scan_points[i].normal = neighbourhood.normal;
            scan_points[i].a2d = neighbourhood.a2d;
        }
    }
}

std::array<double, 9> FeatureExtractor::computeObservabilityScores(const Point3D& pt) {
    const Eigen::Vector3d& x = pt.position;
    const Eigen::Vector3d& n = pt.normal;
    double a2d_sq = pt.a2d * pt.a2d;

    Eigen::Vector3d cross = x.cross(n);

    return {
         a2d_sq * cross.x(),
        -a2d_sq * cross.x(),
         a2d_sq * cross.y(),
        -a2d_sq * cross.y(),
         a2d_sq * cross.z(),
        -a2d_sq * cross.z(),
         a2d_sq * std::abs(n.x()),
         a2d_sq * std::abs(n.y()),
         a2d_sq * std::abs(n.z())
    };
}

std::vector<Point3D> FeatureExtractor::selectObservabilitySamples(
    const std::vector<Point3D>& scan_points,
    const MapManager& map_manager,
    const Eigen::Isometry3d& predicted_pose) const
{
    const size_t num_points = scan_points.size();
    if (num_points == 0) return {};

    std::vector<std::array<double, 9>> all_scores(num_points);
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(num_points); ++i) {
        all_scores[i] = computeObservabilityScores(scan_points[i]);
    }

    std::vector<Point3D> selected_samples;
    selected_samples.reserve(9 * s_samples_);

    for (size_t k = 0; k < 9; ++k) {
        std::vector<size_t> indices(num_points);
        std::iota(indices.begin(), indices.end(), 0);

        std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
            return all_scores[a][k] > all_scores[b][k];
        });

        size_t collected = 0;
        for (size_t idx : indices) {
            if (collected >= s_samples_) break;

            const Point3D& candidate = scan_points[idx];
            if (map_manager.hasCloseNeighbor(predicted_pose * candidate.position, r_max_)) {
                selected_samples.push_back(candidate);
                ++collected;
            }
        }
    }

    return selected_samples;
}
