#pragma once
#include <torch/torch.h>
#include <vector>
#include <deque>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "card.h"
#include "event.h"

// ---------------------------------------------------------------------------
// Number of unique 2-card combos from a 52-card deck: C(52,2) = 1326
// We index them as:  for card_a in 0..51, card_b in (card_a+1)..51
//   combo_idx = card_a * 51 - card_a*(card_a-1)/2 + (card_b - card_a - 1)
// ---------------------------------------------------------------------------
static constexpr int NUM_COMBOS = 1326;
static constexpr int BELIEF_LATENT_DIM = 128;
static constexpr int NUM_EQUITY_BUCKETS = 20;

// ---------------------------------------------------------------------------
// OpponentBeliefAE — Denoising Autoencoder
// Compresses a 1326-dim hand-range probability distribution into a 64-dim
// latent vector.  Trained with 10% Gaussian noise on the input to denoise.
//
//   Encoder: 1326 → 256 (ReLU) → 64
//   Decoder: 64 → 256 (ReLU) → 1326 (Sigmoid)
// ---------------------------------------------------------------------------
struct OpponentBeliefAEImpl : torch::nn::Module {
    torch::nn::Linear enc1{nullptr};
    torch::nn::Linear enc2{nullptr};
    torch::nn::Linear dec1{nullptr};
    torch::nn::Linear dec2{nullptr};

    OpponentBeliefAEImpl() {
        enc1 = register_module("enc1", torch::nn::Linear(NUM_COMBOS, 256));
        enc2 = register_module("enc2", torch::nn::Linear(256, BELIEF_LATENT_DIM));
        dec1 = register_module("dec1", torch::nn::Linear(BELIEF_LATENT_DIM, 256));
        dec2 = register_module("dec2", torch::nn::Linear(256, NUM_COMBOS));
    }

    // Encode a range distribution into latent space
    torch::Tensor encode(const torch::Tensor& range) {
        auto h = torch::relu(enc1(range));
        return enc2(h);    // [B, 64]  — no activation (linear latent)
    }

    // Decode latent back to range
    torch::Tensor decode(const torch::Tensor& latent) {
        auto h = torch::relu(dec1(latent));
        return torch::sigmoid(dec2(h));   // [B, 1326] in (0,1)
    }

    // Full forward: optionally add noise for denoising training
    torch::Tensor forward(const torch::Tensor& range, bool add_noise = false) {
        torch::Tensor x = range;
        if (add_noise) {
            x = x + torch::randn_like(x) * 0.10f;
            x = torch::clamp(x, 0.0f, 1.0f);
        }
        return decode(encode(x));
    }
};
TORCH_MODULE(OpponentBeliefAE);

// ---------------------------------------------------------------------------
// Utility: map two OOPoker Card objects to a combo index in [0, 1326)
// Cards are mapped to 0-51 via getIndex().
// Returns -1 if either card is invalid.
// ---------------------------------------------------------------------------
inline int comboIndex(const Card& a, const Card& b)
{
    int ia = a.getIndex();
    int ib = b.getIndex();
    if (ia < 0 || ib < 0 || ia == ib) return -1;
    if (ia > ib) std::swap(ia, ib);
    // ia < ib, both in [0,51]
    // Triangular number mapping: C(52,2) = 1326 unique combos
    return ia * 51 - ia * (ia - 1) / 2 + (ib - ia - 1);
}

// ---------------------------------------------------------------------------
// OpponentTracker
// Maintains a live 1326-dim range vector for one opponent across a single
// hand.  Uses Bayesian-ish updates: on each observed action, equity buckets
// are adjusted based on the action type.
//
// Also owns the AE and a small replay buffer to train it over time.
// ---------------------------------------------------------------------------
class OpponentTracker {
public:
    OpponentTracker();

    // Reset the range to uniform at the start of each hand
    void resetRange();

    // Update the range based on an observed opponent action
    // action_type: E_FOLD, E_CHECK, E_CALL, E_RAISE
    // pot_odds: current pot odds (0-1)
    // board: current board cards
    void updateRangeFromAction(EventType action_type,
                               float pot_odds,
                               const std::vector<Card>& board);

    // Record a revealed hand at showdown for AE training data
    void recordShowdown(const Card& card1, const Card& card2);

    // Get the 64-dim latent belief as a [1, 64] tensor
    torch::Tensor getLatentBelief();

    // Train the AE on accumulated showdown data (call every N hands)
    void trainAE(int epochs = 3);

    // Get the AE module (for saving/loading weights)
    OpponentBeliefAE& getAE() { return ae; }

private:
    // Current hand-range probabilities (sum ~= 1.0)
    float range[NUM_COMBOS];

    // The denoising autoencoder
    OpponentBeliefAE ae;
    torch::optim::Adam ae_optimizer;

    // Replay buffer: pairs of (range_snapshot, one-hot revealed hand)
    struct ShowdownSample {
        std::vector<float> range_snapshot;  // 1326 floats
        int revealed_combo_idx;             // index of revealed hand
    };
    std::deque<ShowdownSample> replay_buffer;
    static constexpr int MAX_REPLAY = 2048;

    // Helpers
    void initUniformRange();
    void renormalize();

    // Snapshot the current range for the replay buffer
    std::vector<float> snapshotRange() const;
};
