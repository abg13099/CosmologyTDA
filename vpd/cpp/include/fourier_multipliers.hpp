#pragma once
#include <cmath>
#include <limits>

class FourierMultiplier {
public:
    virtual ~FourierMultiplier() = default;
    virtual double log_value(double lambda) const = 0;   
    virtual double dlog_value(double lambda) const = 0; 
    virtual double log_bound() const = 0;     
};

class BandpassMultiplier final : public FourierMultiplier {
public:
    BandpassMultiplier(double t, double s);
    double log_value(double lambda) const override;
    double dlog_value(double lambda) const override;
    double log_bound() const override;
private:
    double t_, s_;
};

class HeatMultiplier final : public FourierMultiplier {
public:
    HeatMultiplier(double t);
    double log_value(double lambda) const override;
    double dlog_value(double lambda) const override;
    double log_bound() const override;
private:
    double t_;
};

class SobolevMultiplier final : public FourierMultiplier {
public:
    SobolevMultiplier(double t, double s);
    double log_value(double lambda) const override;
    double dlog_value(double lambda) const override;
    double log_bound() const override;
private:
    double t_, s_;
};

class MaternMultiplier final : public FourierMultiplier {
public:
    MaternMultiplier(double a, double p);
    double log_value(double lambda) const override;
    double dlog_value(double lambda) const override;
    double log_bound() const override;
private:
    double a_, p_;
};
