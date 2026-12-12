#include <iostream>
#include <cmath>
#include "alignment.h"

int main() {
    Alignment al(200);
    Vec3 still = {0.0, 6.937, 6.937};
    for (int n = 0; n < 200; n++) al.add_still(still);

    double v_still = al.vertical(still);
    double v_bump = al.vertical({0.0, 8.351, 8.351});

    if (std::fabs(v_still) > 1e-9) {
        std::cout << "FAIL: still gave " << v_still << std::endl;
        return 1;
    }
    if (std::fabs(v_bump - 2.0) > 0.01) {
        std::cout << "FAIL: bump gave " << v_bump << std::endl;
        return 1;
    }
    std::cout << "PASS: tilted sensor aligned" << std::endl;
    return 0;
}