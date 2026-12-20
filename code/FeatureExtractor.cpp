#include "FeatureExtractor.h"
#include "MapManager.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>

void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors) {
    const size_t num_points = scan_points.size();
    // need at least k neighbours
    if (num_points < static_cast<size_t>(k_neighbors)) return;

    // build 3d kd-tree over current scan
    const ScanPointCloudAdaptor adaptor{scan_points};
    const ScanKDTree tree(3, adaptor);

    #pragma omp parallel
    {
        std::vector<uint32_t> neighbor_indices(k_neighbors);
        std::vector<double> out_dists_sq(k_neighbors);

        #pragma omp for nowait
        // loop all points
        for (int i = 0; i < static_cast<int>(num_points); ++i) {
            // get k-nearest points
            tree.knnSearch(scan_points[i].position.data(), k_neighbors,
                           neighbor_indices.data(), out_dists_sq.data());

            // compute neighbourhood centroid
            Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
            for (int k = 0; k < k_neighbors; ++k) {
                centroid += scan_points[neighbor_indices[k]].position;
            }
            centroid /= static_cast<double>(k_neighbors);
            // compute covariance matrix around centroid
            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (int k = 0; k < k_neighbors; ++k) {
                Eigen::Vector3d dev = scan_points[neighbor_indices[k]].position - centroid;
                covariance += dev * dev.transpose();
            }
            covariance /= static_cast<double>(k_neighbors);
            // solve eigendecomposition, eigenvalues are ordered ascending
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
            if (solver.info() != Eigen::Success) continue;

            Eigen::Vector3d eigenvalues = solver.eigenvalues();
            Eigen::Matrix3d eigenvectors = solver.eigenvectors();

            // clamp tiny negative rounding errors to 0
            double l1 = std::max(0.0, eigenvalues[2]);
            double l2 = std::max(0.0, eigenvalues[1]);
            double l3 = std::max(0.0, eigenvalues[0]);

            // smallest-variance eigenvector is surface normal
            // PCA leaves the sign free; the signed observability lists need every normal facing the sensor
            Eigen::Vector3d normal = eigenvectors.col(0).normalized();
            if (normal.dot(scan_points[i].position) > 0.0) normal = -normal;
            scan_points[i].normal = normal;

            //standard deviations across axes
            double s1 = std::sqrt(l1);
            double s2 = std::sqrt(l2);
            double s3 = std::sqrt(l3);

            // Planarity score a2D = (sigma2 - sigma3) / sigma1
            // guard against division by zero on degenerate neighborhoods
            scan_points[i].a2d = (s1 > 1e-6) ? ((s2 - s3) / s1) : 0.0;
        }
    }
}
// Computes the 9 observability scores for a single point in the vehicle frame:
// 6 signed rotational scores (roll, pitch, yaw in both directions) + 3 unsigned translational scores.
static std::array<double, 9> computeObservabilityScores(const Point3D& pt) {
    const Eigen::Vector3d& x = pt.position;
    const Eigen::Vector3d& n = pt.normal;
    double a2d_sq = pt.a2d * pt.a2d;

    // Cross product gives rotational leverage about the sensor origin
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

// Indices, in increasing order, of the points with a map neighbor within r_outlier_max under
// predicted_pose: only those can be samples
static std::vector<size_t> nearMapCandidates(const std::vector<Point3D>& scan_points, const MapManager& map_manager,
                                             const Eigen::Isometry3d& predicted_pose, double r_outlier_max) {
    const size_t num_points = scan_points.size();
    std::vector<char> near_map(num_points);
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(num_points); ++i) {
        near_map[i] = map_manager.hasCloseNeighbor(predicted_pose * scan_points[i].position, r_outlier_max);
    }
    std::vector<size_t> candidates;
    for (size_t i = 0; i < num_points; ++i) {
        if (near_map[i]) candidates.push_back(i);
    }
    return candidates;
}

// Selects up to s_samples_per_list best points from each of the 9 observability lists,
std::vector<Point3D> selectObservabilitySamples(
    const std::vector<Point3D>& scan_points,
    const MapManager& map_manager,
    const Eigen::Isometry3d& predicted_pose,
    size_t s_samples_per_list, double r_outlier_max)
{
    const size_t num_points = scan_points.size();
    std::vector<std::array<double, 9>> all_scores(num_points);
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(num_points); ++i) {
        all_scores[i] = computeObservabilityScores(scan_points[i]);
    }
    std::vector<size_t> candidates = nearMapCandidates(scan_points, map_manager, predicted_pose, r_outlier_max);

    // The s best candidates of each of the 9 lists
    const size_t s = std::min(s_samples_per_list, candidates.size());
    std::vector<Point3D> selected_samples;
    selected_samples.reserve(9 * s);
    for (size_t k = 0; k < 9; ++k) {
        std::partial_sort(candidates.begin(), candidates.begin() + s, candidates.end(), [&](size_t a, size_t b) {
            return all_scores[a][k] > all_scores[b][k];
        });
        for (size_t j = 0; j < s; ++j) selected_samples.push_back(scan_points[candidates[j]]);
    }

    return selected_samples;
}

std::vector<Point3D> selectRandomSamples(const std::vector<Point3D>& scan_points, const MapManager& map_manager,
                                         const Eigen::Isometry3d& predicted_pose, size_t num_samples,
                                         double r_outlier_max, std::mt19937& rng) {
    const std::vector<size_t> candidates = nearMapCandidates(scan_points, map_manager, predicted_pose, r_outlier_max);
    std::vector<size_t> chosen;
    std::sample(candidates.begin(), candidates.end(), std::back_inserter(chosen), num_samples, rng);
    std::vector<Point3D> samples;
    samples.reserve(chosen.size());
    for (const size_t i : chosen) samples.push_back(scan_points[i]);
    return samples;
}
