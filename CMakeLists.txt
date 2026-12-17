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

# Core IMLS-SLAM library: ground and small-object removal, features, map and matcher
add_library(imls STATIC
        code/PointCloud.h
        code/PointCloud.cpp
        code/PointCloudAdaptor.h
        code/PointCloudAdaptor.cpp
        code/GroundDetection.h
        code/GroundDetection.cpp
        code/SmallObjectRemoval.h
        code/SmallObjectRemoval.cpp
        code/Point3D.h
        code/MapManager.h
        code/MapManager.cpp
        code/FeatureExtractor.h
        code/FeatureExtractor.cpp
        code/ImlsMatcher.h
        code/ImlsMatcher.cpp
        code/Transforms.h
        code/Transforms.cpp
)

target_include_directories(imls PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/code
)

target_link_libraries(imls PUBLIC
        Eigen3::Eigen
        OpenMP::OpenMP_CXX
)

add_executable(slam
        code/main.cpp
)
target_link_libraries(slam PRIVATE imls)

add_executable(test_features
        code/test/test_features.cpp
)
target_link_libraries(test_features PRIVATE imls)

add_executable(test_imls_matcher
        code/test/test_imls_matcher.cpp
)
target_link_libraries(test_imls_matcher PRIVATE imls)

add_executable(test_kitti_loader
        code/test/test_kittiLoader.cpp
)
target_link_libraries(test_kitti_loader PRIVATE imls)

add_executable(test_map_manager
        code/test/test_map_manager.cpp
)
target_link_libraries(test_map_manager PRIVATE imls)

enable_testing()
add_test(NAME test_features COMMAND test_features)
add_test(NAME test_imls_matcher COMMAND test_imls_matcher)
add_test(NAME test_kitti_loader COMMAND test_kitti_loader)
add_test(NAME test_map_manager COMMAND test_map_manager)

# The evaluation tool's test needs numpy and matplotlib (flake.nix provides them) and skips without them
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME test_evaluate COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_evaluate.py)
    set_tests_properties(test_evaluate PROPERTIES SKIP_RETURN_CODE 77)
endif()
