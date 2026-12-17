#pragma once

#include "Point3D.h"
#include "nanoflann.hpp"

#include <Eigen/Dense>
#include <array>
#include <memory>
#include <vector>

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

// For a KD-Tree that buildIndex() rebuilds in place for every scan, so its buffers are reused
inline const nanoflann::KDTreeSingleIndexAdaptorParams kPerScanTreeParams(
    10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex);

class FeatureExtractor {
public:
    // max_scan_points sizes the normals KD-Tree up front; larger scans still work but grow it.
    explicit FeatureExtractor(size_t s_samples_per_list, double r_outlier_max, size_t max_scan_points = 0);

    // Compute per-point normal vector (via PCA) and planarity score a2D
    void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors = 10);

    // Select top s samples from each of the 9 observability lists
    // scan_points are in the vehicle frame; predicted_pose maps them into the map frame for the
    // outlier check against map_manager.
    std::vector<Point3D> selectObservabilitySamples(const std::vector<Point3D>& scan_points,
                                                   const MapManager& map_manager,
                                                   const Eigen::Isometry3d& predicted_pose) const;

private:
    size_t s_samples_;
    double r_max_;

    // Normals KD-Tree, rebuilt in place for every scan so its buffers are reused
    std::unique_ptr<ScanPointCloudAdaptor> scan_adaptor_;
    std::unique_ptr<ScanKDTree> scan_tree_;

    // Evaluates 9 observability scores for a point in the vehicle frame
    static std::array<double, 9> computeObservabilityScores(const Point3D& pt);
};
