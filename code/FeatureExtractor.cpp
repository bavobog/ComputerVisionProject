#include "code/FeatureExtractor.h"
#include "MapManager.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iostream>
#include <code/nanoflann.hpp>
#include <omp.h>

FeatureExtractor::FeatureExtractor(int s_samples_per_list, double r_outlier_max, size_t max_scan_points)
    : s_samples_(s_samples_per_list), r_max_(r_outlier_max),
      scan_adaptor_(std::make_unique<ScanPointCloudAdaptor>()),
      scan_tree_(std::make_unique<ScanKDTree>(
          3, *scan_adaptor_,
          nanoflann::KDTreeSingleIndexAdaptorParams(10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex))),
      knn_indices_(omp_get_max_threads(), std::vector<uint32_t>(10)),
      knn_dists_(omp_get_max_threads(), std::vector<double>(10)) {
    scan_tree_->vAcc_.reserve(max_scan_points);
    scan_tree_->pool_.reserve(max_scan_points * 24); // its nodes take at most 18 bytes per point on KITTI
    all_scores_.reserve(max_scan_points);
    sorted_indices_.reserve(max_scan_points);
}

void FeatureExtractor::computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors) {
    const size_t num_points = scan_points.size();
    if (num_points < static_cast<size_t>(k_neighbors)) return;

    scan_adaptor_->pts = &scan_points;
    scan_tree_->buildIndex();
    if (knn_indices_.size() < static_cast<size_t>(omp_get_max_threads())) {
        knn_indices_.resize(omp_get_max_threads());
        knn_dists_.resize(omp_get_max_threads());
    }

    #pragma omp parallel
    {
        std::vector<uint32_t>& neighbor_indices = knn_indices_[omp_get_thread_num()];
        std::vector<double>& out_dists_sq = knn_dists_[omp_get_thread_num()];
        neighbor_indices.resize(k_neighbors);
        out_dists_sq.resize(k_neighbors);

        #pragma omp for nowait
        for (int i = 0; i < static_cast<int>(num_points); ++i) {
            scan_tree_->knnSearch(scan_points[i].position.data(), k_neighbors,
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

            scan_points[i].normal = eigenvectors.col(0).normalized();

            double s1 = std::sqrt(l1);
            double s2 = std::sqrt(l2);
            double s3 = std::sqrt(l3);

            scan_points[i].a2d = (s1 > 1e-6) ? ((s2 - s3) / s1) : 0.0;
        }
    }
}

std::array<double, 9> FeatureExtractor::computeObservabilityScores(const Point3D& pt) {
    const Eigen::Vector3d& x = pt.position;
    const Eigen::Vector3d& n = pt.normal;
    double a2d_sq = pt.a2d * pt.a2d;

    Eigen::Vector3d cross = x.cross(n);

    Eigen::Vector3d X_v(1.0, 0.0, 0.0);
    Eigen::Vector3d Y_v(0.0, 1.0, 0.0);
    Eigen::Vector3d Z_v(0.0, 0.0, 1.0);

    return {
         a2d_sq * (cross.dot(X_v)),
        -a2d_sq * (cross.dot(X_v)),
         a2d_sq * (cross.dot(Y_v)),
        -a2d_sq * (cross.dot(Y_v)),
         a2d_sq * (cross.dot(Z_v)),
        -a2d_sq * (cross.dot(Z_v)),
         a2d_sq * std::abs(n.dot(X_v)),
         a2d_sq * std::abs(n.dot(Y_v)),
         a2d_sq * std::abs(n.dot(Z_v))
    };
}

std::vector<Point3D> FeatureExtractor::selectObservabilitySamples(
    const std::vector<Point3D>& scan_points,
    const MapManager& map_manager,
    const Eigen::Isometry3d& predicted_pose)
{
    std::vector<Point3D> selected_samples;
    selectObservabilitySamples(scan_points, map_manager, predicted_pose, selected_samples);
    return selected_samples;
}

void FeatureExtractor::selectObservabilitySamples(
    const std::vector<Point3D>& scan_points,
    const MapManager& map_manager,
    const Eigen::Isometry3d& predicted_pose,
    std::vector<Point3D>& selected_samples)
{
    selected_samples.clear();
    const size_t num_points = scan_points.size();
    if (num_points == 0) return;

    all_scores_.resize(num_points);
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(num_points); ++i) {
        all_scores_[i] = computeObservabilityScores(scan_points[i]);
    }

    selected_samples.reserve(9 * s_samples_);

    for (int k = 0; k < 9; ++k) {
        sorted_indices_.resize(num_points);
        std::iota(sorted_indices_.begin(), sorted_indices_.end(), 0);

        std::sort(sorted_indices_.begin(), sorted_indices_.end(), [&](size_t a, size_t b) {
            return all_scores_[a][k] > all_scores_[b][k];
        });

        int collected = 0;
        for (size_t idx : sorted_indices_) {
            if (collected >= s_samples_) break;

            const auto& candidate = scan_points[idx];

            if (map_manager.isEmpty() || map_manager.hasCloseNeighbor(predicted_pose * candidate.position, r_max_)) {
                selected_samples.push_back(candidate);
                collected++;
            }
        }
    }
}