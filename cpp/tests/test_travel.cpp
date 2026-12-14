#include <iostream>
#include <cmath>
#include "travel.h"

int main() {
    const double dt = 0.01, PI = 3.141592653589793;
    const double sag = 0.0375, travel = 0.150;

    // Test 1: bike standing still, sensor has a bias of 0.1
    TravelEstimator est1(dt, 0.98, 0.98, 0.97, sag, travel);
    double c1 = 0.0;
    for (int n = 0; n < 1000; n++) c1 = est1.step(0.1);
    std::cout << "bias only: " << c1 * 1000 << " mm" << std::endl;

    // Test 2: fork moves up and down 20 mm, 4 times per second
    const double A = 0.020, w = 2 * PI * 4.0;
    TravelEstimator est2(dt, 0.98, 0.98, 0.97, sag, travel);
    double sum_sq = 0.0;
    int count = 0;
    for (int n = 0; n < 1000; n++) {
        double t = n * dt;
        double true_c = sag + A * std::sin(w * t);
        double a_rel = -A * w * w * std::sin(w * t) + 0.1;   // true accel + bias
        double est_c = est2.step(a_rel);
        if (t > 5.0) {
            sum_sq += (est_c - true_c) * (est_c - true_c);
            count++;
        }
    }
    double rmse = std::sqrt(sum_sq / count);
    std::cout << "moving fork RMSE: " << rmse * 1000 << " mm" << std::endl;

    if (std::fabs(c1 - sag) > 0.001 || rmse > 0.008) {
        std::cout << "FAIL" << std::endl;
        return 1;
    }
    std::cout << "PASS" << std::endl;
    return 0;
}