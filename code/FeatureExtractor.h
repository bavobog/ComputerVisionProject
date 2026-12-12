#ifndef FEATURE_EXTRACTOR_HPP
#define FEATURE_EXTRACTOR_HPP

#include <vector>
#include <array>
#include <memory>
#include <Eigen/Dense>
#include <code/nanoflann.hpp>

struct Point3D {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double a2d = 0.0; // Planarity factor
};

// Forward declaration of MapManager
class MapManager;

// Adapter for single-scan KD-Tree used during normal estimation; points at the scan being processed
struct ScanPointCloudAdaptor {
    const std::vector<Point3D>* pts = nullptr;

    [[nodiscard]] inline size_t kdtree_get_point_count() const { return pts ? pts->size() : 0; }

    [[nodiscard]] inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return (*pts)[idx].position[dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

using ScanKDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, ScanPointCloudAdaptor>,
    ScanPointCloudAdaptor, 3, uint32_t>;

class FeatureExtractor {
public:
    // max_scan_points sizes the normals KD-Tree up front; larger scans still work but grow it.
    explicit FeatureExtractor(int s_samples_per_list = 100, double r_outlier_max = 0.20,
                              size_t max_scan_points = 0);

    // 1. Compute per-point normal vector (via PCA) and planarity score a2D
    void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors = 10);

    // 2. Select top s samples from each of the 9 observability lists
    // scan_points are in the vehicle frame; predicted_pose maps them into the map frame for the
    // outlier check against map_manager.
    std::vector<Point3D> selectObservabilitySamples(const std::vector<Point3D>& scan_points,
                                                   const MapManager& map_manager,
                                                   const Eigen::Isometry3d& predicted_pose);
    // Same, writing into selected_samples so a reused buffer does not allocate.
    void selectObservabilitySamples(const std::vector<Point3D>& scan_points,
                                    const MapManager& map_manager,
                                    const Eigen::Isometry3d& predicted_pose,
                                    std::vector<Point3D>& selected_samples);

private:
    int s_samples_;
    double r_max_;

    // Normals KD-Tree, rebuilt in place for every scan so its buffers are reused
    std::unique_ptr<ScanPointCloudAdaptor> scan_adaptor_;
    std::unique_ptr<ScanKDTree> scan_tree_;

    // Scratch reused across scans: per-thread KNN results, and the sampling scores and sort order
    std::vector<std::vector<uint32_t>> knn_indices_;
    std::vector<std::vector<double>> knn_dists_;
    std::vector<std::array<double, 9>> all_scores_;
    std::vector<size_t> sorted_indices_;

    // Evaluates 9 observability scores for a point in the vehicle frame
    static std::array<double, 9> computeObservabilityScores(const Point3D& pt) ;
};

#endif // FEATURE_EXTRACTOR_HPP