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

// A point's neighbourhood at the scale [12] (Demantke et al. 2011) selects, with its
// dimensionality features a1D, a2D, a3D, which sum to 1
struct Neighbourhood {
    int size = 0; // points used, the query point included; 0 when every candidate size is degenerate
    double a1d = 0.0;
    double a2d = 0.0;
    double a3d = 0.0;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();

    // 1, 2 or 3 for a linear, planar or volumetric neighbourhood: the largest a_nD
    [[nodiscard]] int dimension() const;
};

// Candidate sizes for the scale selection: 16 values from kMinNeighbours to kMaxNeighbours, spaced
// with a square factor (k_j = 10 + 90 (j/15)^2) as [12] spaces its 16 radii, minus the repeated 10.
// [12] needs at least 10 points for a PCA; 100 is the upper bound of the k-based form of [12]
// (Weinmann et al. 2015). Sizes are counts, not radii, because the KITTI density falls with range.
inline constexpr std::array<int, 15> kScaleSizes = {10, 12, 14, 16, 20, 24, 30, 36, 42, 50, 58, 68, 78, 88, 100};
inline constexpr int kMinNeighbours = kScaleSizes.front();
inline constexpr int kMaxNeighbours = kScaleSizes.back();

// Two points lie on different scan lines when their elevation angles, seen from the sensor at the
// origin, differ by more than this. HDL-64E lasers are 1/3 to 1/2 deg apart.
inline constexpr double kScanLineGapDeg = 0.15;

// The smallest prefix size of by_distance (a query point's neighbours sorted by distance, the point
// itself first, in the sensor frame) that holds a point of another scan line, or 0 when none does
[[nodiscard]] int twoScanLineSize(const std::vector<Eigen::Vector3d>& by_distance);

// The prefix of by_distance whose size in kScaleSizes, at least min_size, minimises the Shannon
// entropy of (a1D, a2D, a3D), as in [12]. Sizes above by_distance.size() are skipped.
[[nodiscard]] Neighbourhood selectScale(const std::vector<Eigen::Vector3d>& by_distance,
                                        int min_size = kMinNeighbours);

class FeatureExtractor {
public:
    // max_scan_points sizes the normals KD-Tree up front; larger scans still work but grow it.
    explicit FeatureExtractor(size_t s_samples_per_list = 100, double r_outlier_max = 0.20,
                              size_t max_scan_points = 0);

    // Compute per-point normal vector and planarity score a2D from the PCA of the neighbourhood
    // selectScale picks among each point's kMaxNeighbours nearest scan points
    void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points);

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
