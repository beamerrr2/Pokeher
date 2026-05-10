#include "rectified_flow.h"
#include <cmath>

// ===========================================================================
// FlowVelocityNet
// ===========================================================================

FlowVelocityNetImpl::FlowVelocityNetImpl(int context_dim)
    : ctx_dim(context_dim)
{
    // Input = context(224) + x_t(2) + t(1) = 227
    int input_dim = context_dim + FLOW_ACTION_DIM + 1;

    fc1 = register_module("fc1", torch::nn::Linear(input_dim, 128));
    fc2 = register_module("fc2", torch::nn::Linear(128, 64));
    fc3 = register_module("fc3", torch::nn::Linear(64, FLOW_ACTION_DIM));
} // end of FlowVelocityNetImpl constructor

torch::Tensor FlowVelocityNetImpl::forward(
    torch::Tensor x_t,
    torch::Tensor t,
    torch::Tensor context)
{
    // Concatenate: [context, x_t, t] → [B, ctx_dim + 2 + 1]
    auto input = torch::cat({context, x_t, t}, /*dim=*/1);
    auto h = torch::silu(fc1(input));
    h = torch::silu(fc2(h));
    return fc3(h);  // [B, 2] velocity
} // end of FlowVelocityNetImpl::forward

// ===========================================================================
// RectifiedFlowHead
// ===========================================================================

RectifiedFlowHeadImpl::RectifiedFlowHeadImpl(int context_dim)
    : context_dim(context_dim)
{
    velocity_net = register_module("velocity_net", FlowVelocityNet(context_dim));
} // end of RectifiedFlowHeadImpl constructor

// ---------------------------------------------------------------------------
// sample — 8-step Euler ODE integration from N(0, I) noise
// ---------------------------------------------------------------------------
torch::Tensor RectifiedFlowHeadImpl::sample(torch::Tensor context)
{
    int B = context.size(0);
    float dt = 1.0f / (float)FLOW_NUM_STEPS;

    // Start from standard Gaussian noise
    auto x = torch::randn({B, FLOW_ACTION_DIM});

    for (int k = 0; k < FLOW_NUM_STEPS; ++k) {
        float t_val = (float)k / (float)FLOW_NUM_STEPS;
        auto t = torch::full({B, 1}, t_val);

        // Euler step: x_{k+1} = x_k + dt * v_θ(x_k, t, context)
        auto v = velocity_net->forward(x, t, context);
        x = x + dt * v;
    }

    return x;  // [B, 2]  final action vector
} // end of RectifiedFlowHeadImpl::sample

// ---------------------------------------------------------------------------
// flowMatchingLoss — conditional flow matching (rectified flow) objective
//
//   x_0 ~ N(0, I)
//   x_1 = target_action
//   t   ~ U(0, 1)
//   x_t = (1 - t) * x_0 + t * x_1
//   loss = || v_θ(x_t, t, context) - (x_1 - x_0) ||^2
// ---------------------------------------------------------------------------
torch::Tensor RectifiedFlowHeadImpl::flowMatchingLoss(
    torch::Tensor context,
    torch::Tensor target_action)
{
    int B = context.size(0);

    // Source noise
    auto x_0 = torch::randn({B, FLOW_ACTION_DIM});

    // Random time step
    auto t = torch::rand({B, 1});  // [B, 1]

    // Interpolated point on the trajectory
    auto x_t = (1.0f - t) * x_0 + t * target_action;  // [B, 2]

    // Target velocity = straight line from x_0 to x_1
    auto target_velocity = target_action - x_0;  // [B, 2]

    // Predicted velocity
    auto predicted_velocity = velocity_net->forward(x_t, t, context);

    // MSE loss
    return torch::mse_loss(predicted_velocity, target_velocity);
} // end of RectifiedFlowHeadImpl::flowMatchingLoss (full 6D)

// ---------------------------------------------------------------------------
// flowMatchingLoss (street-aware) -- supervises only the executed 2D slice.
//
//   target_2d is embedded into a 6D target at [street*2 : street*2+2].
//   Other dimensions are zeroed so no gradient pressure falls on unused
//   streets. MSE is computed only on the relevant 2D slice.
// ---------------------------------------------------------------------------
torch::Tensor RectifiedFlowHeadImpl::flowMatchingLoss(
    torch::Tensor context,
    torch::Tensor target_2d,
    int street)
{
    int B = context.size(0);

    // Embed 2D target into full 6D space; zero out other streets.
    auto full_target = torch::zeros({B, FLOW_ACTION_DIM});
    full_target.slice(/*dim=*/1, street * 2, street * 2 + 2) = target_2d;

    // Source noise in full 6D
    auto x_0 = torch::randn({B, FLOW_ACTION_DIM});
    auto t   = torch::rand({B, 1});
    auto x_t = (1.0f - t) * x_0 + t * full_target;

    auto target_velocity    = full_target - x_0;
    auto predicted_velocity = velocity_net->forward(x_t, t, context);

    // Loss only on the executed street's 2D slice -- other slices see no signal.
    auto pred_slice = predicted_velocity.slice(1, street * 2, street * 2 + 2);
    auto tgt_slice  = target_velocity.slice(1, street * 2, street * 2 + 2);
    return torch::mse_loss(pred_slice, tgt_slice);
} // end of RectifiedFlowHeadImpl::flowMatchingLoss (street-aware)
