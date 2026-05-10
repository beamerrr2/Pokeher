#pragma once
#include <torch/torch.h>
#include <string>
#include <sstream>

// ---------------------------------------------------------------------------
// BSplineKANLayer
// Replaces a standard linear+activation edge with a learned per-edge cubic
// B-spline activation (the core idea of Kolmogorov-Arnold Networks).
//
// For each output neuron j and input neuron i there is a separate spline
// y_j += sum_k  c_jik * B_k(x_i)   (spline path)
// plus a residual SiLU linear term: y_j += w_ji * silu(x_i)
// ---------------------------------------------------------------------------
struct BSplineKANLayerImpl : torch::nn::Module {
    int in_features;
    int out_features;
    int num_knots;   // grid points (default 8)

    torch::nn::Linear base{nullptr};  // residual SiLU linear path

    BSplineKANLayerImpl(int in_features, int out_features, int num_knots = 8);

    // x: [batch, in] -> basis: [batch, in, num_knots]
    // Fourier (harmonic) basis: DC + sin/cos pairs, defined for all real t.
    torch::Tensor harmonicBasis(const torch::Tensor& x);

    torch::Tensor forward(const torch::Tensor& x);
};
TORCH_MODULE(BSplineKANLayer);

// ---------------------------------------------------------------------------
// BSplineKAN  –  two stacked BSplineKANLayers
// Default: input_dim -> 32 -> output_dim (64 to match old card_embedding output)
// ---------------------------------------------------------------------------
struct BSplineKANImpl : torch::nn::Module {
    BSplineKANLayer layer1{nullptr};
    BSplineKANLayer layer2{nullptr};

    BSplineKANImpl(int input_dim, int hidden_dim = 32, int output_dim = 64);

    torch::Tensor forward(const torch::Tensor& x);
};
TORCH_MODULE(BSplineKAN);

// ---------------------------------------------------------------------------
// KANDriftResult
// Measures how far the agent's current internal representation has drifted
// from a reference embedding (e.g. last winning hand's state).
//
//   belief_drift   = mean |perceived[0:half] - reference[0:half]|
//   behavior_drift = mean |perceived[half: ] - reference[half: ]|
//   total_drift    = average of both
// ---------------------------------------------------------------------------
struct KANDriftResult {
    float belief_drift;
    float behavior_drift;
    float total_drift;
    std::string insight;
};

KANDriftResult computeKANDrift(
    const torch::Tensor& perceived_emb,
    const torch::Tensor& reference_emb
);
