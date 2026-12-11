#pragma once

#include "sampling_method.hpp"

#include <utility>

class RandomSampling : public SamplingMethod {
    private:
        void reset_progress() override;
        void sample() override;
};
