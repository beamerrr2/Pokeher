#pragma once
#include <torch/torch.h>
#include "kan.h"
#include "card_cnn.h"
#include "rectified_flow.h"

// ---------------------------------------------------------------------------
// PokerNetOutput — forward pass returns both action and equity distribution
// ---------------------------------------------------------------------------
struct PokerNetOutput {
    torch::Tensor action_vec;         // [B, 2]  — sampled from Rectified Flow
    torch::Tensor equity_log_probs;   // [B, 20] — log-softmax over equity bins
};
/*
struct PokerNetImpl : torch::nn::Module {
    // 1. Feature extraction layers
    torch::nn::Linear card_embedding{nullptr};
    torch::nn::Linear action_embedding{nullptr};
    torch::nn::LSTM rnn{nullptr};          // Processes the sequence of actions (history)
    torch::nn::Linear opponent_context{nullptr}; // Processes long-term opponent stats

    // 2. The "Vector" Head (Your custom geometry)
    torch::nn::Linear action_head{nullptr}; 

    PokerNetImpl(int input_size, int hidden_size) {
        // Embed cards/game state into a vector
        card_embedding = register_module("card_embed", torch::nn::Linear(input_size, 64));
        action_embedding = register_module("action_embed", torch::nn::Linear(3, 64));
        
        // LSTM takes (seq_len, batch, input_size)
        rnn = register_module("rnn", torch::nn::LSTM(torch::nn::LSTMOptions(64, hidden_size).num_layers(1)));
        
        // Compress opponent stats
        opponent_context = register_module("opp_ctx", torch::nn::Linear(10, 32)); // Assuming 10 stats

        // Output: 2 values (X, Y) for your vector regression
        action_head = register_module("action_head", torch::nn::Linear(hidden_size + 32, 2));
    }

    torch::Tensor forward(torch::Tensor game_state, torch::Tensor hidden_state, torch::Tensor opp_stats) {
        // 1. Process current game state
        auto x = torch::relu(card_embedding(game_state));
        
        // 2. Process history via LSTM
        // Note: In real impl, you manage the LSTM hidden tuple (h_n, c_n)
        auto rnn_out = rnn(x.unsqueeze(0)); 
        auto rnn_last_step = std::get<0>(rnn_out).squeeze(0);

        // 3. Process opponent context (Exploitative part)
        auto ctx = torch::relu(opponent_context(opp_stats));

        // 4. Combine (Concatenate)
        auto combined = torch::cat({rnn_last_step, ctx}, 1);

        // 5. Output Vector (x, y)
        return action_head(combined); 
    }
torch::Tensor forward_with_history(torch::Tensor static_feat, torch::Tensor history_seq, torch::Tensor opp_ctx)
{
  // encode static cards
  auto x_static = torch::relu(card_embedding(static_feat));
  auto x_history = torch::relu(action_embedding(history_seq));

  // process history sequence through rnn
  // rnn returns a tuple: {output, {h_n, c_n}}
  auto rnn_output = rnn(history_seq);
  auto last_hidden = std::get<0>(rnn_output)[-1]; // get final timestep

  auto x_opp = torch::relu(opponent_context(opp_ctx));
  auto combined = torch::cat({x_static, last_hidden, x_opp}, 1);

  return action_head(combined);
} // end of forward_with_history

};

*/
struct PokerNetImpl : torch::nn::Module {
    // ---- Card + board embedding: CNN → KAN ----
    CardCNN card_cnn{nullptr};                     // [B,2,4,13] + [B,9] → [B, 64]

    // ---- Action history: embed → LSTM → KAN on final hidden ----
    torch::nn::Linear action_embedding{nullptr};   // 3 → 64
    torch::nn::LSTM rnn{nullptr};                  // LSTM(64 → hidden_size)
    BSplineKAN history_kan{nullptr};               // hidden_size → 64 → 128

    // ---- Opponent context (from Denoising AE latent) ----
    torch::nn::Linear opponent_context{nullptr};   // 128 → 32

    // ---- Board texture encoder ----
    torch::nn::Linear board_encoder{nullptr};      // 8 → 32

    // ---- Policy head: 8-step Rectified Flow (Milestone 5) ----
    // Replaces the old Linear(224→2) action_head
    RectifiedFlowHead flow_head{nullptr};           // 256-dim context → [B, 2]

    // ---- Equity histogram head: KAN (Milestone 4) ----
    // card_cnn(64) + history_kan(128) + opp(32) + board(32) = 256 → 20 equity bins
    BSplineKAN equity_kan{nullptr};                // 256 → 64 → 20

    // ---- Opponent drift KAN + LoRA adapter ----
    // Encodes per-hand flat game state into a 16-dim drift embedding.
    // The LoRA adapter translates the between-hand drift signal into a
    // 6-dim additive bias on the flow head's 3-street action plan.
    // Scale = L2 norm of drift_vec: fires strongly when opponent shifts
    // strategy (high drift), near-zero when opponent is consistent.
    BSplineKAN         drift_kan{nullptr};         // 23 → 32 → 16
    torch::nn::Linear  lora_A{nullptr};            // 16 → 4  (low-rank bottleneck)
    torch::nn::Linear  lora_B{nullptr};            // 4  → 6  (up-project to action dim)

    static constexpr int CONTEXT_DIM  = 256;       // 64 + 128 + 32 + 32
    static constexpr int DRIFT_EMB    = 16;
    static constexpr int LORA_RANK    = 4;

    PokerNetImpl(int /*input_size (unused now)*/, int hidden_size) {
        // 1. Card CNN: Conv2d(2ch → 16 → 32) + BSplineKAN(73→32→64)
        card_cnn = register_module("card_cnn", CardCNN());

        // 2. History branch: Linear embed → LSTM → KAN
        action_embedding = register_module("action_embed", torch::nn::Linear(3, 64));
        rnn = register_module("rnn",
            torch::nn::LSTM(torch::nn::LSTMOptions(64, hidden_size).num_layers(1)));
        // KAN smooths the LSTM's final hidden state
        history_kan = register_module("history_kan", BSplineKAN(hidden_size, 64, 128));

        // 3. Opponent context (128-dim latent from OpponentBeliefAE)
        opponent_context = register_module("opp_ctx",     torch::nn::Linear(128, 32));

        // 4. Board texture encoder (8 handcrafted features → 32-dim)
        board_encoder    = register_module("board_enc",   torch::nn::Linear(8,   32));

        // 4. Rectified Flow policy head (replaces Linear action_head)
        flow_head = register_module("flow_head", RectifiedFlowHead(CONTEXT_DIM));

        // 5. KAN equity histogram: 256 → 64 → 20 (one per equity bin)
        equity_kan = register_module("equity_kan", BSplineKAN(CONTEXT_DIM, 64, 20));

        // 6. Drift KAN + LoRA: opponent adaptation adapter
        drift_kan = register_module("drift_kan", BSplineKAN(23, 32, DRIFT_EMB));
        lora_A    = register_module("lora_A",    torch::nn::Linear(DRIFT_EMB, LORA_RANK));
        lora_B    = register_module("lora_B",    torch::nn::Linear(LORA_RANK, FLOW_ACTION_DIM));
        // Zero-init lora_B so the adapter is a no-op at the start of training
        torch::nn::init::zeros_(lora_B->weight);
        torch::nn::init::zeros_(lora_B->bias);
    }

    // -----------------------------------------------------------------------
    // getContext — builds the 256-dim feature vector (used by flow + equity)
    //   card_matrix : [B, 2, 4, 13]
    //   game_state  : [B, 9]
    //   history_seq : [seq_len, B, 3]
    //   opp_ctx     : [B, 128]
    //   board_feat  : [B, 8]   board texture features
    // Returns       : [B, 256]
    // -----------------------------------------------------------------------
    torch::Tensor getContext(
        torch::Tensor card_matrix,
        torch::Tensor game_state,
        torch::Tensor history_seq,
        torch::Tensor opp_ctx,
        torch::Tensor board_feat)
    {
        // 1. Card + game-state embedding through CNN → KAN
        auto x_cards = card_cnn->forward(card_matrix, game_state);  // [B, 64]

        // 2. History through LSTM → KAN
        auto x_history = torch::relu(action_embedding(history_seq)); // [S, B, 64]
        auto rnn_output = rnn(x_history);
        auto last_hidden = std::get<0>(rnn_output)[-1];              // [B, hidden_size]
        auto x_hist = history_kan->forward(last_hidden);             // [B, 128]

        // 3. Opponent context
        auto x_opp = torch::relu(opponent_context(opp_ctx));         // [B, 32]

        // 4. Board texture
        auto x_board = torch::relu(board_encoder(board_feat));       // [B, 32]

        // 5. Concatenate → [B, 256]
        return torch::cat({x_cards, x_hist, x_opp, x_board}, 1);
    }

    // -----------------------------------------------------------------------
    // applyLoRA — shifts flow_action by a drift-scaled low-rank bias.
    //
    //   drift_vec  : [B, 16]  current_emb - prev_emb  (zero if no prev hand)
    //   flow_action: [B, 6]   raw 3-street plan from flow_head->sample()
    //
    //   bias  = lora_B( relu( lora_A( drift_vec ) ) )   [B, 6]
    //   scale = ||drift_vec||_2                          [B, 1]  (auto-gate)
    //   out   = flow_action + scale * bias
    //
    //   lora_B is zero-initialised so the adapter starts as identity and
    //   learns to exploit opponent drift only when gradients support it.
    // -----------------------------------------------------------------------
    torch::Tensor applyLoRA(torch::Tensor flow_action,
                            torch::Tensor drift_vec)
    {
        auto scale = drift_vec.norm(2, /*dim=*/1, /*keepdim=*/true);  // [B, 1]
        auto bias  = lora_B(torch::relu(lora_A(drift_vec)));          // [B, 6]
        return flow_action + scale * bias;
    }

    // -----------------------------------------------------------------------
    // forward_with_history — returns both action (from flow) and equity dist
    //   Returns PokerNetOutput { action_vec [B,2], equity_log_probs [B,20] }
    // -----------------------------------------------------------------------
    PokerNetOutput forward_with_history(
        torch::Tensor card_matrix,
        torch::Tensor game_state,
        torch::Tensor history_seq,
        torch::Tensor opp_ctx,
        torch::Tensor board_feat)
    {
        auto ctx = getContext(card_matrix, game_state, history_seq, opp_ctx, board_feat);

        // Policy: 8-step Rectified Flow ODE sampling
        auto action = flow_head->sample(ctx);                         // [B, 2]

        // Equity: KAN → log_softmax
        auto equity_logits = equity_kan->forward(ctx);                // [B, 20]
        auto equity_lp = torch::log_softmax(equity_logits, /*dim=*/1); // [B, 20]

        return {action, equity_lp};
    }
};



TORCH_MODULE(PokerNet);
