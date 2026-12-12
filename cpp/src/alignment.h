#pragma once
#include <array>
#include <cmath>

using Vec3 = std::array<double, 3>;

class Alignment {
public:
    Alignment(int n_calib) : n_calib_(n_calib) {}

    bool ready() const { return count_ >= n_calib_; }

    void add_still(const Vec3& f) {
        for (int i = 0; i < 3; i++) sum_[i] += f[i];
        count_++;
        if (ready()) {
            double len = std::sqrt(sum_[0]*sum_[0] + sum_[1]*sum_[1] + sum_[2]*sum_[2]);
            g_ = len / count_;
            for (int i = 0; i < 3; i++) up_[i] = sum_[i] / len;
        }
    }

    double vertical(const Vec3& f) const {
        return f[0]*up_[0] + f[1]*up_[1] + f[2]*up_[2] - g_;
    }

private:
    int n_calib_;
    int count_ = 0;
    Vec3 sum_ = {0, 0, 0};
    Vec3 up_ = {0, 0, 1};
    double g_ = 9.81;
};