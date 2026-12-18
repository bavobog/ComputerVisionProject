#include "VerticalAngle.h"

#include <cmath>

void correctVerticalAngle(std::vector<Point3D>& scan, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    for (Point3D& point : scan) {
        Eigen::Vector3d& p = point.position;
        const double r = std::hypot(p.x(), p.y());
        if (r == 0) continue;
        const double k = (r * c - p.z() * s) / r;
        p.z() = r * s + p.z() * c;
        p.x() *= k;
        p.y() *= k;
    }
}
