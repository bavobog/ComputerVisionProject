cmake_minimum_required(VERSION 3.17)
project(imls_slam CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenMP for parallelizing loop computations
find_package(OpenMP REQUIRED)

# Locate Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Core IMLS-SLAM library (Task B: MapManager + FeatureExtractor, Task C: ImlsMatcher)
add_library(imls STATIC
        code/MapManager.h
        code/MapManager.cpp
        code/FeatureExtractor.h
        code/FeatureExtractor.cpp
        code/ImlsMatcher.h
        code/ImlsMatcher.cpp
)

target_include_directories(imls PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(imls PUBLIC
        Eigen3::Eigen
        OpenMP::OpenMP_CXX
)

add_executable(test_features
        code/test/test_featureExtractor.cpp
)
target_link_libraries(test_features PRIVATE imls)

add_executable(test_imls_matcher
        code/test/test_imlsMatcher.cpp
)
target_link_libraries(test_imls_matcher PRIVATE imls)

enable_testing()
add_test(NAME test_features COMMAND test_features)
add_test(NAME test_imls_matcher COMMAND test_imls_matcher)
