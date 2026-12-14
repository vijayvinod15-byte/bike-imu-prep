#pragma once
#include "highpass.h"

class TravelEstimator {
public:
    TravelEstimator(double dt, double a_hp, double leak_v, double leak_x,
                    double sag, double travel)
        : dt_(dt), hp_(a_hp), leak_v_(leak_v), leak_x_(leak_x),
          sag_(sag), travel_(travel) {}

    double step(double a_rel) {
        double a = hp_.step(a_rel);
        v_ = leak_v_ * v_ + a * dt_;
        x_ = leak_x_ * x_ + v_ * dt_;

        double c = x_ + sag_;
        if (c < 0.0)     { x_ = -sag_;          if (v_ < 0) v_ = 0; }
        if (c > travel_) { x_ = travel_ - sag_; if (v_ > 0) v_ = 0; }
        return x_ + sag_;
    }

private:
    double dt_;
    HighPass hp_;
    double leak_v_, leak_x_, sag_, travel_;
    double v_ = 0.0, x_ = 0.0;
};