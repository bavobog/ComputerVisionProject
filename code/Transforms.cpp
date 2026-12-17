#include "Transforms.h"

std::vector<Eigen::Vector3d> transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose)
{
    std::vector<Eigen::Vector3d> out;
    out.reserve(scan.size());
    for (const Point3D& pt : scan) out.push_back(pose * pt.position);
    return out;
}

Eigen::Isometry3d predictNextPose(
    const Eigen::Isometry3d& prev_prev_pose,
    const Eigen::Isometry3d& prev_pose)
{
    Eigen::Isometry3d pred = prev_pose * (prev_prev_pose.inverse() * prev_pose);
    pred.linear() = Eigen::Quaterniond(pred.linear()).normalized().toRotationMatrix();
    return pred;
}
