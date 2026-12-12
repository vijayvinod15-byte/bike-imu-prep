#include <iostream>
#include <cmath>
#include "highpass.h"

int main() {
    HighPass hp(0.98);
    double y = 0.0;
    for (int n = 0; n < 300; n++) y = hp.step(0.1);

    if (std::fabs(y) < 0.001) {
        std::cout << "PASS: bias removed" << std::endl;
        return 0;
    }
    std::cout << "FAIL: output " << y << std::endl;
    return 1;
}