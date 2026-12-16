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
