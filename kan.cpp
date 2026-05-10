#include "kan.h"
#include <cmath>

// ---------------------------------------------------------------------------
// BSplineKANLayerImpl
// ---------------------------------------------------------------------------

BSplineKANLayerImpl::BSplineKANLayerImpl(int in_f, int out_f, int num_k)
    : in_features(in_f), out_features(out_f), num_knots(num_k)
{
    // Learnable harmonic coefficients [out_features, in_features, num_knots]
    // Same shape as before — einsum paths unchanged.
    register_parameter("spline_coeffs",
        torch::randn({out_f, in_f, num_k}) * 0.1f);

    // No grid buffer needed: harmonic basis is defined analytically for all t.

    // Residual SiLU linear path (standard KAN formulation)
    base = register_module("base", torch::nn::Linear(in_f, out_f));
} // end of BSplineKANLayerImpl constructor

torch::Tensor BSplineKANLayerImpl::harmonicBasis(const torch::Tensor& x)
{
    // x: [B, in_features]
    // Returns: [B, in_features, num_knots]
    //
    // Fourier basis: DC + sin/cos pairs up to K frequencies.
    // Defined everywhere on R — no dead zones outside [-1,1] like cubic hats.
    // Gradient bounded by k*pi per frequency, preventing the drift explosions
    // caused by the B-spline basis returning zero for out-of-range inputs.
    int K = (num_knots - 1) / 2;
    std::vector<torch::Tensor> terms;
    terms.push_back(torch::ones_like(x).unsqueeze(-1));  // DC term [B, in, 1]
    for (int k = 1; k <= K; k++) {
        float freq = (float)k * (float)M_PI;
        terms.push_back(torch::sin(freq * x).unsqueeze(-1));
        terms.push_back(torch::cos(freq * x).unsqueeze(-1));
    }
    // pad to exact num_knots count if num_knots is even
    while ((int)terms.size() < num_knots)
        terms.push_back(torch::cos((float)(K + 1) * (float)M_PI * x).unsqueeze(-1));
    return torch::cat(terms, /*dim=*/-1);  // [B, in, num_knots]
} // end of harmonicBasis

torch::Tensor BSplineKANLayerImpl::forward(const torch::Tensor& x)
{
    // ------ Harmonic basis path ------
    // basis: [B, in, num_knots]
    auto basis   = harmonicBasis(x);
    auto coeffs  = named_parameters()["spline_coeffs"];  // [out, in, num_knots]

    // y_j = sum_i sum_k  c_jik * B_k(x_i)   =>  einsum biG,oiG->bо
    auto spline_out = torch::einsum("biG,oiG->bo", {basis, coeffs});  // [B, out]

    // ------ Residual SiLU path ------
    auto residual = base(torch::silu(x));   // [B, out]

    return spline_out + residual;
} // end of forward

// ---------------------------------------------------------------------------
// BSplineKANImpl
// ---------------------------------------------------------------------------

BSplineKANImpl::BSplineKANImpl(int input_dim, int hidden_dim, int output_dim)
{
    layer1 = register_module("layer1", BSplineKANLayer(input_dim,  hidden_dim));
    layer2 = register_module("layer2", BSplineKANLayer(hidden_dim, output_dim));
} // end of BSplineKANImpl constructor

torch::Tensor BSplineKANImpl::forward(const torch::Tensor& x)
{
    auto h = layer1->forward(x);   // [B, hidden_dim]
    return layer2->forward(h);     // [B, output_dim]
} // end of forward

// ---------------------------------------------------------------------------
// computeKANDrift
// ---------------------------------------------------------------------------

KANDriftResult computeKANDrift(
    const torch::Tensor& perceived_emb,
    const torch::Tensor& reference_emb)
{
    KANDriftResult r;
    int dim  = (int)perceived_emb.size(1);
    int half = dim / 2;

    // First half encodes "belief" (hand strength / equity reading)
    r.belief_drift = torch::abs(
        perceived_emb.slice(1, 0, half) -
        reference_emb.slice(1, 0, half)
    ).mean().item<float>();

    // Second half encodes "behavior" (aggression / sizing)
    r.behavior_drift = torch::abs(
        perceived_emb.slice(1, half, dim) -
        reference_emb.slice(1, half, dim)
    ).mean().item<float>();

    r.total_drift = (r.belief_drift + r.behavior_drift) / 2.0f;

    std::ostringstream oss;
    if (r.belief_drift   > 0.72f)   // 0.18 * 4 — recalibrated for harmonic basis scale
        oss << " [WARNING] Belief over-estimation on mid-strength hands.";
    if (r.behavior_drift > 0.88f)   // 0.22 * 4
        oss << " [WARNING] Behavior spline mismatch (aggression too flat).";
    if (r.total_drift    > 1.20f)   // 0.30 * 4
        oss << " [ALERT] High total drift - consider retraining.";
    r.insight = oss.str();

    return r;
} // end of computeKANDrift
