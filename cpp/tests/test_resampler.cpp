#include <iostream>
#include <cmath>
#include "resampler.h"

int main() {
    Resampler rs(10.0);
    double times[] = {1.2, 10.3, 19.8, 30.4, 40.1};
    int count = 0;
    for (double t : times) {
        for (auto& p : rs.push(t, 2.0 * t)) {
            if (std::fabs(p.second - 2.0 * p.first) > 1e-9) {
                std::cout << "FAIL at grid " << p.first << std::endl;
                return 1;
            }
            count++;
        }
    }
    if (count != 4) {
        std::cout << "FAIL: expected 4 grid points, got " << count << std::endl;
        return 1;
    }
    std::cout << "PASS: resampler exact on a straight line" << std::endl;
    return 0;
}