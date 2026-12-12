#ifndef ALLOC_COUNTER_HPP
#define ALLOC_COUNTER_HPP

#include <cstdint>

// Counts calls to global operator new, all variants. Memory taken from ::malloc directly is
// not counted: nanoflann's PooledAllocator (kd-tree nodes), Eigen's aligned_malloc for
// dynamic-size matrices, C stdio, and kittiLoader's read buffer.
struct AllocSnapshot {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
};

AllocSnapshot allocSnapshot();

// MSVC Debug builds (checked iterators) allocate a container proxy per vector on top of its buffer.
#if defined(_MSC_VER) && defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL > 0
constexpr std::uint64_t kAllocsPerVector = 2;
#else
constexpr std::uint64_t kAllocsPerVector = 1;
#endif

inline AllocSnapshot operator-(const AllocSnapshot& after, const AllocSnapshot& before) {
    return {after.count - before.count, after.bytes - before.bytes};
}

#endif // ALLOC_COUNTER_HPP
