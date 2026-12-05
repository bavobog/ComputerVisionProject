#ifndef TEST_CHECK_HPP
#define TEST_CHECK_HPP

#include <iostream>

inline int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL: " #cond << std::endl;   \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#endif // TEST_CHECK_HPP
