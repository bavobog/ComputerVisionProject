set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

build type="Debug":
    cmake -S . -B build/{{type}} -G Ninja -DCMAKE_BUILD_TYPE={{type}}
    cmake --build build/{{type}}

test type="Debug": (build type)
    ctest --test-dir build/{{type}} --output-on-failure

clean:
    rm -rf build out
