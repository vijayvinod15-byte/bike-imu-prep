#include <iostream>
#include "resampler.h"

int main() {
    resampler rs(10.0);
    double times[] = {1.2, 10.3, 19.8, 30.4, 40.1};
    for (double t : times) {
        double x = 2.0 * t;
        for (auto& p : rs.push(t, x)) {
            std::cout << "grid " << p.first << " ms: " << p.second << std::endl;
        }
    }
    return 0;
}