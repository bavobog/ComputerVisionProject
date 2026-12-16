#include "Transforms.h"

std::vector<Point3D> transformScan(
    const std::vector<Point3D>& scan,
    const Eigen::Isometry3d& pose)
{
    std::vector<Point3D> out;
    out.reserve(scan.size());
    const Eigen::Matrix3d R = pose.linear();
    for (const Point3D& pt : scan) {
        Point3D transformed;
        transformed.position = pose * pt.position;
        transformed.normal = R * pt.normal;
        transformed.a2d = pt.a2d;
        out.push_back(transformed);
    }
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
