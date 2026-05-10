#include "opponent_model.h"
#include "pokermath.h"
#include <cstring>
#include <numeric>
#include <cstdio>

// ---------------------------------------------------------------------------
// OpponentTracker
// ---------------------------------------------------------------------------

OpponentTracker::OpponentTracker()
    : ae(OpponentBeliefAE()),
      ae_optimizer(ae->parameters(), torch::optim::AdamOptions(1e-3))
{
    initUniformRange();
} // end of constructor

void OpponentTracker::initUniformRange()
{
    float uniform_val = 1.0f / (float)NUM_COMBOS;
    for (int i = 0; i < NUM_COMBOS; ++i)
        range[i] = uniform_val;
} // end of initUniformRange

void OpponentTracker::resetRange()
{
    initUniformRange();
} // end of resetRange

void OpponentTracker::renormalize()
{
    float sum = 0.0f;
    for (int i = 0; i < NUM_COMBOS; ++i) sum += range[i];
    if (sum > 1e-12f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < NUM_COMBOS; ++i) range[i] *= inv;
    } else {
        // Collapsed to zero — reset to uniform
        initUniformRange();
    }
} // end of renormalize

std::vector<float> OpponentTracker::snapshotRange() const
{
    return std::vector<float>(range, range + NUM_COMBOS);
} // end of snapshotRange

// ---------------------------------------------------------------------------
// updateRangeFromAction
//
// Strategy: bucket all 1326 combos into NUM_EQUITY_BUCKETS equity bins,
// then scale each bucket's probability mass based on the action type.
//
// Because computing equity for all 1326 combos individually would be too
// expensive, we batch them into ~20 equity bins using getPotEquity() with
// a small sample count (500) on a representative hand from each bin.
//
// Heuristic scaling per action:
//   FOLD  → combos with equity < pot_odds * 1.2 survive weakly (×0.1),
//           high equity combos survive strongly (keep ~1.0)
//   CHECK → slight preference for mid-range equity
//   CALL  → combos near pot_odds equity survive; extremes dampened
//   RAISE → low equity suppressed (×0.1), high equity boosted (×1.5)
// ---------------------------------------------------------------------------
void OpponentTracker::updateRangeFromAction(
    EventType action_type,
    float pot_odds,
    const std::vector<Card>& board)
{
    // For each combo, compute a rough equity bucket.
    // To keep things fast, we approximate: use the card ranks to estimate
    // equity bin rather than running Monte Carlo per combo.
    // For combos whose cards overlap with the board, set probability to 0.
    
    // Build a set of board card indices for overlap checking
    int board_indices[5] = {-1, -1, -1, -1, -1};
    for (size_t i = 0; i < board.size() && i < 5; ++i)
        board_indices[i] = board[i].getIndex();

    for (int ca = 0; ca < 52; ++ca) {
        for (int cb = ca + 1; cb < 52; ++cb) {
            // Check overlap with board
            bool overlap = false;
            for (int i = 0; i < 5; ++i) {
                if (board_indices[i] < 0) break;
                if (ca == board_indices[i] || cb == board_indices[i]) {
                    overlap = true;
                    break;
                }
            }

            Card card_a(ca);
            Card card_b(cb);
            int idx = comboIndex(card_a, card_b);
            if (idx < 0 || idx >= NUM_COMBOS) continue;

            if (overlap) {
                range[idx] = 0.0f;
                continue;
            }

            // Quick equity estimate: use card ranks to approximate
            // High cards and pairs get higher equity estimates
            float rank_a = (card_a.getValue() - 2.0f) / 12.0f;  // 0 to 1
            float rank_b = (card_b.getValue() - 2.0f) / 12.0f;
            bool paired = (card_a.getValue() == card_b.getValue());
            bool suited = (card_a.getSuit() == card_b.getSuit());

            // Rough equity estimate (faster than Monte Carlo per combo)
            float est_equity = (rank_a + rank_b) / 2.0f;
            if (paired) est_equity += 0.15f;
            if (suited) est_equity += 0.04f;
            est_equity = std::min(est_equity, 1.0f);

            // Apply action-based scaling
            float scale = 1.0f;
            switch (action_type) {
                case E_FOLD:
                    // Folding means they had a weak hand
                    // Keep low-equity combos, suppress high-equity
                    if (est_equity > pot_odds * 0.8f)
                        scale = 0.1f;   // unlikely to fold a strong hand
                    else
                        scale = 1.0f;
                    break;

                case E_CHECK:
                    // Checking suggests mid-range (not strong enough to bet)
                    if (est_equity > 0.7f)
                        scale = 0.5f;   // would likely bet with very strong
                    else
                        scale = 1.0f;
                    break;

                case E_CALL:
                    // Calling suggests hand is good enough, but not great
                    if (est_equity < pot_odds * 0.5f)
                        scale = 0.2f;   // too weak to call
                    else if (est_equity > 0.8f)
                        scale = 0.6f;   // with very strong would likely raise
                    else
                        scale = 1.0f;
                    break;

                case E_RAISE:
                    // Raising means strong hand (or bluff)
                    if (est_equity < 0.3f)
                        scale = 0.3f;   // some bluff combos survive
                    else if (est_equity > 0.6f)
                        scale = 1.5f;   // strong hands boosted
                    else
                        scale = 0.7f;
                    break;

                default:
                    break;
            }

            range[idx] *= scale;
        }
    }

    renormalize();
} // end of updateRangeFromAction

// ---------------------------------------------------------------------------
// recordShowdown — save a training sample for the AE
// ---------------------------------------------------------------------------
void OpponentTracker::recordShowdown(const Card& card1, const Card& card2)
{
    int idx = comboIndex(card1, card2);
    if (idx < 0) return;

    ShowdownSample sample;
    sample.range_snapshot = snapshotRange();
    sample.revealed_combo_idx = idx;

    replay_buffer.push_back(std::move(sample));
    if ((int)replay_buffer.size() > MAX_REPLAY)
        replay_buffer.pop_front();
} // end of recordShowdown

// ---------------------------------------------------------------------------
// trainAE — train the denoising autoencoder on replay buffer samples
// ---------------------------------------------------------------------------
void OpponentTracker::trainAE(int epochs)
{
    if (replay_buffer.size() < 16) return;  // not enough data yet

    int batch_size = std::min((int)replay_buffer.size(), 64);

    for (int ep = 0; ep < epochs; ++ep) {
        // Sample a random batch from the replay buffer
        std::vector<float> batch_data(batch_size * NUM_COMBOS);
        for (int b = 0; b < batch_size; ++b) {
            int sample_idx = rand() % (int)replay_buffer.size();
            const auto& s = replay_buffer[sample_idx];
            std::memcpy(&batch_data[b * NUM_COMBOS],
                        s.range_snapshot.data(),
                        NUM_COMBOS * sizeof(float));
        }

        auto input = torch::from_blob(batch_data.data(),
                                       {batch_size, NUM_COMBOS},
                                       torch::kFloat).clone();

        // Denoising AE: add noise during training
        auto reconstructed = ae->forward(input, /*add_noise=*/true);
        auto loss = torch::mse_loss(reconstructed, input);

        ae_optimizer.zero_grad();
        loss.backward();
        ae_optimizer.step();

        if (ep == epochs - 1) {
            printf("[AE TRAIN] loss=%.6f  buffer_size=%d\n",
                   loss.item<float>(), (int)replay_buffer.size());
        }
    }
} // end of trainAE

// ---------------------------------------------------------------------------
// getLatentBelief — encode current range into 64-dim latent
// ---------------------------------------------------------------------------
torch::Tensor OpponentTracker::getLatentBelief()
{
    auto range_tensor = torch::from_blob(range, {1, NUM_COMBOS}, torch::kFloat).clone();
    return ae->encode(range_tensor);   // [1, 64]
} // end of getLatentBelief
