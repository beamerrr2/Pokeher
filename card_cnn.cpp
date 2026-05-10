#include "card_cnn.h"

// ---------------------------------------------------------------------------
// CardCNNImpl
// ---------------------------------------------------------------------------

CardCNNImpl::CardCNNImpl()
{
    // Conv block 1: 2 channels → 16 filters, 3×3, same-ish padding
    conv1 = register_module("conv1",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(2, 16, {3, 3}).padding({1, 1})));
    bn1   = register_module("bn1", torch::nn::BatchNorm2d(16));

    // Conv block 2: 16 → 32 filters, 3×3, same padding
    conv2 = register_module("conv2",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(16, 32, {3, 3}).padding({1, 1})));
    bn2   = register_module("bn2", torch::nn::BatchNorm2d(32));

    // After conv2 the spatial size is still 4×13 (same padding, no pooling)
    // → flatten = 32 * 4 * 13 = 1664
    conv_proj = register_module("conv_proj", torch::nn::Linear(32 * 4 * 13, 64));

    // KAN on top: conv_features(64) + game_state(9) = 73 → hidden 32 → output 64
    kan = register_module("kan", BSplineKAN(73, 32, 64));
} // end of constructor

torch::Tensor CardCNNImpl::forward(
    const torch::Tensor& card_matrix,   // [B, 2, 4, 13]
    const torch::Tensor& game_state)    // [B, 9]
{
    // ---- CNN path ----
    auto x = torch::relu(bn1(conv1(card_matrix)));   // [B, 16, 4, 13]
    x      = torch::relu(bn2(conv2(x)));             // [B, 32, 4, 13]
    x      = x.flatten(1);                           // [B, 1664]
    x      = torch::relu(conv_proj(x));              // [B, 64]

    // ---- Concatenate with game-state features and pass through KAN ----
    auto combined = torch::cat({x, game_state}, /*dim=*/1);  // [B, 73]
    return kan->forward(combined);                            // [B, 64]
} // end of forward
