#include "code/bench/AllocCounter.h"

#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::atomic<std::uint64_t> allocCount{0};
std::atomic<std::uint64_t> allocBytes{0};

void* countedMalloc(std::size_t size) noexcept {
    allocCount.fetch_add(1, std::memory_order_relaxed);
    allocBytes.fetch_add(size, std::memory_order_relaxed);
    return std::malloc(size == 0 ? 1 : size);
}

void* countedAlignedMalloc(std::size_t size, std::align_val_t align) noexcept {
    allocCount.fetch_add(1, std::memory_order_relaxed);
    allocBytes.fetch_add(size, std::memory_order_relaxed);
    const std::size_t alignment = static_cast<std::size_t>(align);
    const std::size_t rounded = (size + alignment - 1) / alignment * alignment;  // aligned_alloc needs a multiple
#ifdef _WIN32
    return _aligned_malloc(rounded == 0 ? alignment : rounded, alignment);
#else
    return std::aligned_alloc(alignment, rounded == 0 ? alignment : rounded);
#endif
}

void alignedFree(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* orThrow(void* ptr) {
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

} // namespace

AllocSnapshot allocSnapshot() {
    return {allocCount.load(std::memory_order_relaxed), allocBytes.load(std::memory_order_relaxed)};
}

void* operator new(std::size_t size) { return orThrow(countedMalloc(size)); }
void* operator new[](std::size_t size) { return orThrow(countedMalloc(size)); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return countedMalloc(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return countedMalloc(size); }

void* operator new(std::size_t size, std::align_val_t align) { return orThrow(countedAlignedMalloc(size, align)); }
void* operator new[](std::size_t size, std::align_val_t align) { return orThrow(countedAlignedMalloc(size, align)); }
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return countedAlignedMalloc(size, align);
}
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return countedAlignedMalloc(size, align);
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }

void operator delete(void* ptr, std::align_val_t) noexcept { alignedFree(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { alignedFree(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { alignedFree(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { alignedFree(ptr); }
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { alignedFree(ptr); }
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { alignedFree(ptr); }
