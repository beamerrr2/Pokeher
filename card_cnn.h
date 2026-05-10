#pragma once
#include <torch/torch.h>
#include "kan.h"

// ---------------------------------------------------------------------------
// CardCNN
// Embeds hole cards + board into a spatial 4×13 (suit × rank) binary image
// with 2 input channels (hole cards, board cards), processes through Conv2d
// layers, then feeds the flattened output through a small B-spline KAN to
// learn smooth rank/suit interactions.
//
// Input  : two tensors produced by TensorConverter::infoToCardMatrix()
//            card_matrix [batch, 2, 4, 13]   (channel 0 = hole, channel 1 = board)
//            game_state  [batch, 9]           (pot, stack, call, wager, pos, equity, odds, m, active)
//
// Output : [batch, 64]  combined card + game-state embedding
// ---------------------------------------------------------------------------
struct CardCNNImpl : torch::nn::Module {

    // --- Conv layers on the 4×13 card image ---
    torch::nn::Conv2d conv1{nullptr};   // [2, 16, 3×3]
    torch::nn::Conv2d conv2{nullptr};   // [16, 32, 3×3]
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};

    // After conv2 with padding the spatial dims are still 4×13 → flatten = 32*4*13 = 1664
    // A linear projects to a manageable size before the KAN
    torch::nn::Linear conv_proj{nullptr};  // 1664 → 64

    // --- KAN on top of CNN features + game-state ---
    // Input: 64 (conv projection) + 9 (game state) = 73
    BSplineKAN kan{nullptr};  // 73 → 32 → 64

    CardCNNImpl();

    // card_matrix: [B, 2, 4, 13],  game_state: [B, 9]
    torch::Tensor forward(const torch::Tensor& card_matrix,
                          const torch::Tensor& game_state);
};
TORCH_MODULE(CardCNN);
