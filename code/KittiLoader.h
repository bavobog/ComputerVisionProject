#pragma once

#include "Point3D.h"

#include <string>
#include <vector>

// Replaces points with the scan in filename, at most 250,000 points; drops a trailing partial record
void kittiLoader(const std::string& filename, std::vector<Point3D>& points);
