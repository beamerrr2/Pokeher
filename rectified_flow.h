#pragma once
#include <torch/torch.h>

// ---------------------------------------------------------------------------
// Rectified Flow Policy Head  (Milestone 5)
//
// Instead of directly regressing an action vector, we learn a velocity field
// v_θ(x_t, t, context) that transports standard Gaussian noise x_0 into
// actions x_1 along straight-line (rectified) trajectories.
//
// Training objective (flow matching / conditional flow matching):
//   x_0 ~ N(0, I)
//   x_1 = target action
//   t   ~ U(0, 1)
//   x_t = (1 - t) * x_0 + t * x_1
//   L   = || v_θ(x_t, t, context) - (x_1 - x_0) ||^2
//
// Inference (8-step Euler ODE):
//   x_0 ~ N(0, I)
//   dt  = 1 / NUM_STEPS
//   for k = 0 .. NUM_STEPS-1:
//       x_{k+1} = x_k + dt * v_θ(x_k, k/K, context)
//   action = x_{NUM_STEPS}
// ---------------------------------------------------------------------------

static constexpr int FLOW_ACTION_DIM  = 6;  // 3 streets x 2D each (preflop/flop/turn)
static constexpr int FLOW_STREET_DIM  = 2;  // 2D per street slice
static constexpr int FLOW_NUM_STEPS   = 8;

// ---------------------------------------------------------------------------
// FlowVelocityNet — MLP that predicts the velocity vector
//
//   Input:  (context_dim + FLOW_ACTION_DIM + 1) — concat of features, x_t, t
//   Output: FLOW_ACTION_DIM                     — velocity in action space
//
//   Architecture: fc1(D→128) → SiLU → fc2(128→64) → SiLU → fc3(64→2)
// ---------------------------------------------------------------------------
struct FlowVelocityNetImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr};
    torch::nn::Linear fc2{nullptr};
    torch::nn::Linear fc3{nullptr};

    int ctx_dim;

    FlowVelocityNetImpl(int context_dim);

    // x_t     : [B, 2]          — current point on the ODE trajectory
    // t       : [B, 1]          — scalar time in [0, 1]
    // context : [B, context_dim] — conditioning features
    // Returns : [B, 2]          — predicted velocity
    torch::Tensor forward(torch::Tensor x_t,
                          torch::Tensor t,
                          torch::Tensor context);
};
TORCH_MODULE(FlowVelocityNet);

// ---------------------------------------------------------------------------
// RectifiedFlowHead — wraps velocity net with ODE sampling and loss
// ---------------------------------------------------------------------------
struct RectifiedFlowHeadImpl : torch::nn::Module {
    FlowVelocityNet velocity_net{nullptr};
    int context_dim;

    RectifiedFlowHeadImpl(int context_dim);

    // ---- Inference: 8-step Euler ODE from Gaussian noise ------------------
    // Returns [B, 2] sampled action
    torch::Tensor sample(torch::Tensor context);

    // ---- Training loss: flow matching objective ---------------------------
    // target_action : [B, 6] — the full 3-street plan
    // Returns scalar loss (mean over batch)
    torch::Tensor flowMatchingLoss(torch::Tensor context,
                                   torch::Tensor target_action);

    // ---- Training loss: street-aware (2D slice, used by AIRL) -------------
    // target_2d : [B, 2] — the 2D action taken on the given street
    // street    : 0=preflop, 1=flop, 2=turn/river
    // MSE is computed only on the [street*2 : street*2+2] output slice.
    torch::Tensor flowMatchingLoss(torch::Tensor context,
                                   torch::Tensor target_2d,
                                   int street);
};
TORCH_MODULE(RectifiedFlowHead);
