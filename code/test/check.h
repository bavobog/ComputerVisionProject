#pragma once

#include <iostream>

inline int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL: " #cond << std::endl;   \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

// main's exit code: 0 if every CHECK passed
inline int report() {
    if (g_failures == 0) return 0;
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
}
