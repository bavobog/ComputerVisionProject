#pragma once

#include "Point3D.h"

#include <Eigen/Dense>
#include <random>
#include <vector>

class MapManager;

// Compute per-point normal vector (via PCA) and planarity score a2D
void computeNormalsAndPlanarity(std::vector<Point3D>& scan_points, int k_neighbors = 10);

// Select the top s_samples_per_list samples from each of the 9 observability lists, keeping only
// points within r_outlier_max of the map. scan_points are in the vehicle frame; predicted_pose maps
// them into the map frame for that check against map_manager.
std::vector<Point3D> selectObservabilitySamples(const std::vector<Point3D>& scan_points,
                                               const MapManager& map_manager,
                                               const Eigen::Isometry3d& predicted_pose,
                                               size_t s_samples_per_list, double r_outlier_max);

// The paper's random sampling (Table III): up to num_samples distinct points drawn by rng from the
// points that pass the same r_outlier_max test against the map as selectObservabilitySamples
std::vector<Point3D> selectRandomSamples(const std::vector<Point3D>& scan_points, const MapManager& map_manager,
                                         const Eigen::Isometry3d& predicted_pose, size_t num_samples,
                                         double r_outlier_max, std::mt19937& rng);
