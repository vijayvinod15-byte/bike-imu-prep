#pragma once

class HighPass {
public:
    HighPass(double a) : a_(a) {}

    double step(double x) {
        double y = a_ * (prev_out_ + x - prev_in_);
        prev_in_ = x;
        prev_out_ = y;
        return y;
    }


private:
    double a_;
    double prev_in_ = 0.0;
    double prev_out_ = 0.0;
};

