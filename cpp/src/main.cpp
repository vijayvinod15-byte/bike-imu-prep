#include <iostream>
#include "highpass.h"

int main() {
    highpass hp(0.98);
    for (int n = 0; n < 300; n++) {
        double y = hp.step(0.1);
        if (n % 50 == 0) {
            std::cout << "sample " << n << ": " << y << std::endl;
        }
    }
    return 0;
}
