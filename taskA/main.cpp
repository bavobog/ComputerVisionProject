#include <iostream>
#include "PointCloud.h"
#include "PointCloudAdaptor.h"
#include "GroundDetection.h"
#include "SmallObjectRemoval.h"
#include <fstream>


void printMinimumHeights(const PointCloud& point_cloud) {

    std::vector<float> heights;

    for (size_t i = 0; i < point_cloud.points.size(); i++) {
        heights.push_back(point_cloud.points[i].z);
    }

    std::sort(heights.begin(), heights.end());

    if (heights.size() < 20) {
        std::cout << "Not enough points" << std::endl;
        return;
    }

    std::cout << "Minimum height: " << heights[0] << std::endl;
    std::cout << "Second lowest: " << heights[1] << std::endl;
    std::cout << "10th lowest: " << heights[9] << std::endl;
    std::cout << "20th lowest: " << heights[19] << std::endl;
}




int main() {

    // Load scan
    std::string filename = "data_odometry_velodyne/dataset/sequences/00/velodyne/000001.bin";
    PointCloud point_cloud = kittiLoader(filename);
    printMinimumHeights(point_cloud);
    std::cout << "Loaded points: " << point_cloud.points.size() << std::endl;

    // Make dataadaptor for flann
    PointCloudAdaptor adaptor(point_cloud);

    // Construct kd tree

    KDTree tree(3, adaptor);

    // Build tree
    tree.buildIndex();

    removeSmallObjects(point_cloud, tree);    

    return 0;
}