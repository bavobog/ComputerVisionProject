#ifndef KITTI_POSES_HPP
#define KITTI_POSES_HPP

#include <Eigen/Geometry>

#include <string>
#include <vector>

// A pose maps a frame's sensor coordinates into the world: p_world = T * p.
// KITTI poses.txt is in the left camera frame; calib.txt's Tr maps velodyne to left camera.
//
// The load and save functions throw std::runtime_error if the file cannot be opened.

// poses.txt: one row-major 3x4 [R|t] per line, read as stored (left camera frame).
std::vector<Eigen::Isometry3d> loadKittiPoses(const std::string& path);

// Writes poses in the same 3x4-per-line format that loadKittiPoses reads.
void saveKittiPoses(const std::string& path, const std::vector<Eigen::Isometry3d>& poses);

// The Tr line of calib.txt: velodyne to left camera. Throws if the file has no Tr line.
Eigen::Isometry3d loadKittiCalibTr(const std::string& path);

// Converts left-camera poses to velodyne poses: T_velo = Tr^-1 * T_cam * Tr.
std::vector<Eigen::Isometry3d> kittiCameraToVelodyne(
    const std::vector<Eigen::Isometry3d>& cameraPoses,
    const Eigen::Isometry3d& tr);

#endif // KITTI_POSES_HPP
