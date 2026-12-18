# Offline loop closure over the poses slam wrote. Builds against main's code/ (the imls library) without
# changing it: cmake -S improvements/loop-closure -B build/loopclose -DCMAKE_BUILD_TYPE=Release
cmake_minimum_required(VERSION 3.17)
project(loopclose CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Only the targets this folder links (imls) are built from the repository root
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. imls EXCLUDE_FROM_ALL)

add_library(loopclosure STATIC
        src/LoopClosure.h
        src/LoopClosure.cpp
        src/PoseGraph.h
        src/PoseGraph.cpp
        src/VerticalAngle.h
        src/VerticalAngle.cpp
)
target_include_directories(loopclosure PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(loopclosure PUBLIC imls)

add_executable(loopclose src/loopclose.cpp)
target_link_libraries(loopclose PRIVATE loopclosure)

# Reporting only: checks accepted loops against ground truth by scan overlap
add_executable(loopaudit tools/loopaudit.cpp)
target_link_libraries(loopaudit PRIVATE loopclosure)

enable_testing()
add_executable(test_pose_graph test/test_pose_graph.cpp)
target_include_directories(test_pose_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../code/test)
target_link_libraries(test_pose_graph PRIVATE loopclosure)
add_test(NAME test_pose_graph COMMAND test_pose_graph)
