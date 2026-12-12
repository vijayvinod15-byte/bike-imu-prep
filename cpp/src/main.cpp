#include <iostream>
#include "alignment.h"

int main() {
    Alignment al(200);
    Vec3 still = {0.0, 6.937, 6.937};
    for (int n = 0; n < 200; n++) al.add_still(still);

    std::cout << "still:  " << al.vertical(still) << std::endl;

    Vec3 bump = {0.0, 8.351, 8.351};
    std::cout << "bump:   " << al.vertical(bump) << std::endl;
    return 0;
}