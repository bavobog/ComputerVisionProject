cmake_minimum_required(VERSION 3.17)
project(imls_slam CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Warnings everywhere, never errors. Debug builds on Linux and macOS also run ASan and UBSan.
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(NOT WIN32) # MinGW, CLion's default Windows toolchain, ships no sanitizer runtimes
        set(SANITIZE_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
        add_compile_options("$<$<CONFIG:Debug>:${SANITIZE_FLAGS}>")
        add_link_options("$<$<CONFIG:Debug>:${SANITIZE_FLAGS}>")
    endif()
endif()

# OpenMP for parallelizing loop computations
find_package(OpenMP REQUIRED)

# Locate Eigen3
find_package(Eigen3 3.3 NO_MODULE QUIET)
if(NOT TARGET Eigen3::Eigen)
    message(STATUS "Eigen3 not found, fetching Eigen 3.4.0")
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW) # extracted files get the extraction time
    endif()
    FetchContent_Declare(eigen
            URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
            URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
            SOURCE_SUBDIR headers-only # no CMakeLists.txt there, so Eigen's own build is skipped
    )
    FetchContent_MakeAvailable(eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
endif()

# Core IMLS-SLAM library (Task A: kittiLoader, Task B: MapManager + FeatureExtractor,
# Task C: ImlsMatcher, shared: KittiPoses)
add_library(imls STATIC
        taskA/PointCloud.h
        taskA/PointCloud.cpp
        code/KittiPoses.h
        code/KittiPoses.cpp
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

# Allocation measurement: replaces global operator new, so only the bench and the allocation
# guard tests link it, never imls.
add_library(allocCounter STATIC
        code/bench/AllocCounter.h
        code/bench/AllocCounter.cpp
)
target_include_directories(allocCounter PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(allocBench
        code/bench/AllocBench.cpp
)
target_link_libraries(allocBench PRIVATE imls allocCounter)

add_executable(test_features
        code/test/test_featureExtractor.cpp
)
target_link_libraries(test_features PRIVATE imls)

add_executable(test_imls_matcher
        code/test/test_imlsMatcher.cpp
)
target_link_libraries(test_imls_matcher PRIVATE imls)

add_executable(test_kitti_poses
        code/test/test_kittiPoses.cpp
)
target_link_libraries(test_kitti_poses PRIVATE imls)

add_executable(test_kitti_loader
        code/test/test_kittiLoader.cpp
)
target_link_libraries(test_kitti_loader PRIVATE imls)

add_executable(test_alloc_counter
        code/test/test_allocCounter.cpp
)
target_link_libraries(test_alloc_counter PRIVATE allocCounter)

add_executable(test_kitti_loader_allocations
        code/test/test_kittiLoaderAllocations.cpp
)
target_link_libraries(test_kitti_loader_allocations PRIVATE imls allocCounter)

add_executable(test_normals_allocations
        code/test/test_normalsAllocations.cpp
)
target_link_libraries(test_normals_allocations PRIVATE imls allocCounter)

enable_testing()
add_test(NAME test_features COMMAND test_features)
add_test(NAME test_imls_matcher COMMAND test_imls_matcher)
add_test(NAME test_kitti_poses COMMAND test_kitti_poses)
add_test(NAME test_kitti_loader COMMAND test_kitti_loader)
add_test(NAME test_alloc_counter COMMAND test_alloc_counter)
add_test(NAME test_kitti_loader_allocations COMMAND test_kitti_loader_allocations)
add_test(NAME test_normals_allocations COMMAND test_normals_allocations)
