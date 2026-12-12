#pragma once
#include <vector>
#include <utility>
#include <cmath>

class Resampler {
    public:    
    std::vector<std::pair<double, double>> push(double t, double x) {
        std::vector<std::pair<double, double>> out;
        if (!has_prev_) {
            has_prev_ = true;
            prev_t_ = t;
            prev_x_ = x;
            next_grid_ = std::ceil(t / period_) * period_;
            return out;
        }
                if (t <= prev_t_) {
            return out;
        }
        while (next_grid_ <= t) {
            double w = (next_grid_ - prev_t_) / (t - prev_t_);
            out.push_back({next_grid_, prev_x_ + w * (x - prev_x_)});
            next_grid_ += period_;
        }
        prev_t_ = t;
        prev_x_ = x;
        return out;
    }
    Resampler(double period) : period_(period) {}
    private:
    double period_;
    bool has_prev_ = false;
    double prev_t_ = 0.0;
    double prev_x_ = 0.0;
    double next_grid_ = 0.0;
};