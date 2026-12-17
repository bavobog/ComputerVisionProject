#include "FeatureExtractor.h"
#include "MapManager.h"
#include "nanoflann.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

struct ScanPointCloudAdaptor {
    const std::vector<Point3D>& pts;

    [[nodiscard]] inline size_t kdtree_get_point_count() const { return pts.size(); }

    [[nodiscard]] inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return pts[idx].position[dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

using ScanKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, ScanPointCloudAdaptor>,
    ScanPointCloudAdaptor, 3, uint32_t>;

} // namespace

void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors) {
    const size_t num_points = scan_points.size();
    if (num_points < static_cast<size_t>(k_neighbors)) return;

    const ScanPointCloudAdaptor adaptor{scan_points};
    const ScanKDTree tree(3, adaptor);

    #pragma omp parallel
    {
        std::vector<uint32_t> neighbor_indices(k_neighbors);
        std::vector<double> out_dists_sq(k_neighbors);

        #pragma omp for nowait
        for (int i = 0; i < static_cast<int>(num_points); ++i) {
            tree.knnSearch(scan_points[i].position.data(), k_neighbors,
                           neighbor_indices.data(), out_dists_sq.data());

            Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
            for (int k = 0; k < k_neighbors; ++k) {
                centroid += scan_points[neighbor_indices[k]].position;
            }
            centroid /= static_cast<double>(k_neighbors);

            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (int k = 0; k < k_neighbors; ++k) {
                Eigen::Vector3d dev = scan_points[neighbor_indices[k]].position - centroid;
                covariance += dev * dev.transpose();
            }
            covariance /= static_cast<double>(k_neighbors);

            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
            if (solver.info() != Eigen::Success) continue;

            Eigen::Vector3d eigenvalues = solver.eigenvalues();
            Eigen::Matrix3d eigenvectors = solver.eigenvectors();

            double l1 = std::max(0.0, eigenvalues[2]);
            double l2 = std::max(0.0, eigenvalues[1]);
            double l3 = std::max(0.0, eigenvalues[0]);

            // PCA leaves the sign free; the signed observability lists need every normal facing the sensor
            Eigen::Vector3d normal = eigenvectors.col(0).normalized();
            if (normal.dot(scan_points[i].position) > 0.0) normal = -normal;
            scan_points[i].normal = normal;

            double s1 = std::sqrt(l1);
            double s2 = std::sqrt(l2);
            double s3 = std::sqrt(l3);

            scan_points[i].a2d = (s1 > 1e-6) ? ((s2 - s3) / s1) : 0.0;
        }
    }
}

static std::array<double, 9> computeObservabilityScores(const Point3D& pt) {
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

std::vector<Point3D> selectObservabilitySamples(
    const std::vector<Point3D>& scan_points,
    const MapManager& map_manager,
    const Eigen::Isometry3d& predicted_pose,
    size_t s_samples_per_list, double r_outlier_max)
{
    const size_t num_points = scan_points.size();
    std::vector<std::array<double, 9>> all_scores(num_points);
    std::vector<char> near_map(num_points); // only points with a map neighbor within r_max can be samples
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(num_points); ++i) {
        all_scores[i] = computeObservabilityScores(scan_points[i]);
        near_map[i] = map_manager.hasCloseNeighbor(predicted_pose * scan_points[i].position, r_outlier_max);
    }
    std::vector<size_t> candidates;
    for (size_t i = 0; i < num_points; ++i) {
        if (near_map[i]) candidates.push_back(i);
    }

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
