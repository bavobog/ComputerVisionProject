#include "PointCloud.h"
#include <fstream>


PointCloud kittiLoader(const std::string& filename) {
    PointCloud point_cloud;
    // allocate 4 MB buffer (only ~130*4*4 KB are needed)
    int32_t num = 1000000;
    float *data = (float*)malloc(num*sizeof(float));

    // pointers
    float *px = data+0;
    float *py = data+1;
    float *pz = data+2;
    float *pr = data+3;

    // load point cloud
    FILE *stream;
    stream = fopen (filename.c_str(),"rb");
    stream = fopen(filename.c_str(), "rb");

    if (stream == nullptr) {
        free(data);
        throw std::runtime_error("Could not open file");
    }
    num = fread(data,sizeof(float),num,stream)/4;
    for (int32_t i=0; i<num; i++) {
    point_cloud.points.push_back(tPoint{*px,*py,*pz,*pr});
    px+=4; py+=4; pz+=4; pr+=4;
    }
    fclose(stream);
    free(data);
    return point_cloud;

}