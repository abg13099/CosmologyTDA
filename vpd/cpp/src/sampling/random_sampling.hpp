#pragma once

#include "sampling_method.hpp"


class RandomSampling : public SamplingMethod {
    private:
        void reset_progress() override;
        void sample() override;
};
