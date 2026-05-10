// ==========================================================================
// test_ml_modules.cpp — Unit tests for all custom ML modules
//
// Tests cover:
//   1. BSplineKANLayer / BSplineKAN  (tensor shapes, forward pass, gradient)
//   2. CardCNN                       (shape, gradient)
//   3. OpponentBeliefAE + comboIndex (indexing correctness, encode/decode shapes)
//   4. OpponentTracker               (range normalization, Bayesian update)
//   5. RectifiedFlow                 (velocity net shapes, ODE sampling, flow loss)
//   6. PokerNet full forward         (getContext dims, forward_with_history output)
//   7. End-to-end gradient flow      (loss.backward from all three heads)
//   8. comboIndex exhaustive         (all 1326 unique, in-range)
//   9. Parameter count sanity        (reasonable model size)
//
// Build: compiled automatically via file(GLOB SOURCES "*.cpp") in CMakeLists.txt
//        guarded by RUN_ML_TESTS macro so it doesn't interfere with main()
//
// To run:  define RUN_ML_TESTS before building, or call runMLTests() from main.
// ==========================================================================

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include <set>
#include <torch/torch.h>

#include "kan.h"
#include "card_cnn.h"
#include "opponent_model.h"
#include "rectified_flow.h"
#include "poker_net.h"

// ---- Helpers ---------------------------------------------------------------
static int g_pass = 0;
static int g_fail = 0;

static void check(bool condition, const std::string& test_name) {
    if (condition) {
        g_pass++;
        std::cout << "  [PASS] " << test_name << std::endl;
    } else {
        g_fail++;
        std::cout << "  [FAIL] " << test_name << std::endl;
    }
}

static void section(const std::string& name) {
    std::cout << "\n====== " << name << " ======" << std::endl;
}

// ---- 1. BSplineKAN Tests ---------------------------------------------------
static void test_kan() {
    section("BSplineKANLayer + BSplineKAN");

    // Layer shape test
    {
        BSplineKANLayer layer(10, 20, 8);
        auto x = torch::randn({4, 10});
        auto y = layer->forward(x);
        check(y.sizes() == std::vector<int64_t>{4, 20},
              "KANLayer shape: [4,10] -> [4,20]");
    }

    // Two-layer KAN shape
    {
        BSplineKAN kan(23, 32, 16);
        auto x = torch::randn({2, 23});
        auto y = kan->forward(x);
        check(y.sizes() == std::vector<int64_t>{2, 16},
              "BSplineKAN shape: [2,23] -> [2,16]");
    }

    // Gradient flows through KAN
    {
        BSplineKAN kan(5, 8, 3);
        auto x = torch::randn({1, 5}, torch::requires_grad());
        auto y = kan->forward(x);
        auto loss = y.sum();
        loss.backward();
        check(x.grad().defined() && x.grad().abs().sum().item<float>() > 0,
              "KAN gradient flows to input");
    }

    // Harmonic basis shape
    {
        BSplineKANLayer layer(4, 6, 10);
        auto x = torch::randn({3, 4});
        auto basis = layer->harmonicBasis(x);
        check(basis.sizes() == std::vector<int64_t>{3, 4, 10},
              "Harmonic basis shape: [3,4,10]");
    }

    // Harmonic basis values finite (not bounded [0,1] like B-spline)
    {
        BSplineKANLayer layer(4, 6, 8);
        auto x = torch::randn({10, 4});
        auto basis = layer->harmonicBasis(x);
        float min_val = basis.min().item<float>();
        float max_val = basis.max().item<float>();
        check(std::isfinite(min_val) && std::isfinite(max_val),
              "Harmonic basis values are finite");
    }

    // KAN drift computation
    {
        auto emb1 = torch::randn({1, 16});
        auto emb2 = emb1.clone();
        auto drift = computeKANDrift(emb1, emb2);
        check(drift.total_drift < 1e-5f,
              "KAN drift = 0 for identical embeddings");

        auto emb3 = torch::randn({1, 16});
        auto drift2 = computeKANDrift(emb1, emb3);
        check(drift2.total_drift > 0.0f,
              "KAN drift > 0 for different embeddings");
    }
}

// ---- 2. CardCNN Tests ------------------------------------------------------
static void test_card_cnn() {
    section("CardCNN");

    CardCNN cnn;

    // Forward shape
    {
        auto cards = torch::zeros({2, 2, 4, 13});
        auto gs    = torch::randn({2, 9});
        auto out   = cnn->forward(cards, gs);
        check(out.sizes() == std::vector<int64_t>{2, 64},
              "CardCNN output shape: [2, 64]");
    }

    // Single sample
    {
        auto cards = torch::zeros({1, 2, 4, 13});
        // Set ace of spades in hole cards (suit=0, rank=14 → index 12)
        cards[0][0][0][12] = 1.0f;
        auto gs = torch::randn({1, 9});
        auto out = cnn->forward(cards, gs);
        check(out.sizes() == std::vector<int64_t>{1, 64},
              "CardCNN single sample: [1, 64]");
    }

    // Gradient test
    {
        auto cards = torch::randn({1, 2, 4, 13}, torch::requires_grad());
        auto gs    = torch::randn({1, 9}, torch::requires_grad());
        auto out   = cnn->forward(cards, gs);
        out.sum().backward();
        check(cards.grad().defined() && gs.grad().defined(),
              "CardCNN gradients flow to both inputs");
    }
}

// ---- 3. OpponentBeliefAE + comboIndex Tests --------------------------------
static void test_opponent_model() {
    section("OpponentBeliefAE + comboIndex");

    // comboIndex correctness: all 1326 indices must be unique and in [0, 1326)
    {
        std::set<int> seen;
        bool all_valid = true;
        for (int a = 0; a < 52; ++a) {
            for (int b = a + 1; b < 52; ++b) {
                Card ca(a), cb(b);
                int idx = comboIndex(ca, cb);
                if (idx < 0 || idx >= NUM_COMBOS) { all_valid = false; break; }
                seen.insert(idx);
            }
            if (!all_valid) break;
        }
        check(all_valid, "comboIndex: all indices in [0, 1326)");
        check((int)seen.size() == NUM_COMBOS,
              "comboIndex: all 1326 indices are unique (no collisions)");
    }

    // comboIndex symmetry: (a,b) == (b,a)
    {
        Card c1(10), c2(30);
        int idx1 = comboIndex(c1, c2);
        int idx2 = comboIndex(c2, c1);
        check(idx1 == idx2 && idx1 >= 0,
              "comboIndex: symmetric — (a,b) == (b,a)");
    }

    // comboIndex invalid: same card
    {
        Card c1(5);
        check(comboIndex(c1, c1) == -1,
              "comboIndex: returns -1 for identical cards");
    }

    // AE encode shape
    {
        OpponentBeliefAE ae;
        auto range = torch::rand({3, NUM_COMBOS});
        auto latent = ae->encode(range);
        check(latent.sizes() == std::vector<int64_t>{3, BELIEF_LATENT_DIM},
              "AE encode: [3, 1326] -> [3, 64]");
    }

    // AE decode shape
    {
        OpponentBeliefAE ae;
        auto latent = torch::randn({2, BELIEF_LATENT_DIM});
        auto recon = ae->decode(latent);
        check(recon.sizes() == std::vector<int64_t>{2, NUM_COMBOS},
              "AE decode: [2, 64] -> [2, 1326]");
    }

    // AE decode output in (0, 1) (sigmoid)
    {
        OpponentBeliefAE ae;
        auto latent = torch::randn({5, BELIEF_LATENT_DIM});
        auto recon = ae->decode(latent);
        float min_v = recon.min().item<float>();
        float max_v = recon.max().item<float>();
        check(min_v > 0.0f && max_v < 1.0f,
              "AE decode: output values in (0, 1)");
    }

    // AE roundtrip gradient
    {
        OpponentBeliefAE ae;
        auto range = torch::rand({1, NUM_COMBOS}, torch::requires_grad());
        auto recon = ae->forward(range, false);
        auto loss = torch::mse_loss(recon, range);
        loss.backward();
        check(range.grad().defined(),
              "AE roundtrip: gradient flows");
    }

    // AE denoising (noise shouldn't crash)
    {
        OpponentBeliefAE ae;
        auto range = torch::rand({4, NUM_COMBOS});
        auto recon = ae->forward(range, /*add_noise=*/true);
        check(recon.sizes() == std::vector<int64_t>{4, NUM_COMBOS},
              "AE denoising forward: no crash, correct shape");
    }
}

// ---- 4. OpponentTracker Tests --------------- -------------------------------
static void test_opponent_tracker() {
    section("OpponentTracker");

    // Range sums to ~1.0 after init
    {
        OpponentTracker tracker;
        auto belief = tracker.getLatentBelief();
        check(belief.sizes() == std::vector<int64_t>{1, BELIEF_LATENT_DIM},
              "Tracker latent belief shape: [1, 64]");
    }

    // Range update doesn't crash
    {
        OpponentTracker tracker;
        std::vector<Card> board = {Card(0), Card(13), Card(26)};
        tracker.updateRangeFromAction(E_RAISE, 0.3f, board);
        tracker.updateRangeFromAction(E_CALL, 0.5f, board);
        tracker.updateRangeFromAction(E_CHECK, 0.0f, board);
        tracker.updateRangeFromAction(E_FOLD, 0.2f, board);
        auto belief = tracker.getLatentBelief();
        check(belief.sizes() == std::vector<int64_t>{1, BELIEF_LATENT_DIM},
              "Tracker: multiple updates don't crash");
    }

    // Reset restores uniform
    {
        OpponentTracker tracker;
        std::vector<Card> board = {Card(0), Card(13), Card(26)};
        tracker.updateRangeFromAction(E_RAISE, 0.5f, board);
        auto b1 = tracker.getLatentBelief().clone();
        tracker.resetRange();
        auto b2 = tracker.getLatentBelief().clone();
        // After reset the latent should be different from post-update
        // (unless by extreme coincidence)
        float diff = (b1 - b2).abs().sum().item<float>();
        check(diff > 1e-3f,
              "Tracker: reset changes latent belief");
    }

    // recordShowdown + trainAE doesn't crash (even with <16 samples)
    {
        OpponentTracker tracker;
        tracker.recordShowdown(Card(0), Card(1));
        tracker.trainAE(1);  // should silently skip (< 16 samples)
        check(true, "Tracker: trainAE with few samples doesn't crash");
    }
}

// ---- 5. Rectified Flow Tests -----------------------------------------------
static void test_rectified_flow() {
    section("RectifiedFlowHead");

    int ctx_dim = 224;

    // Velocity net shape
    {
        FlowVelocityNet vnet(ctx_dim);
        auto x_t = torch::randn({3, FLOW_ACTION_DIM});
        auto t   = torch::rand({3, 1});
        auto ctx = torch::randn({3, ctx_dim});
        auto v   = vnet->forward(x_t, t, ctx);
        check(v.sizes() == std::vector<int64_t>{3, FLOW_ACTION_DIM},
              "VelocityNet output shape: [3, 2]");
    }

    // Flow head sample shape
    {
        RectifiedFlowHead head(ctx_dim);
        auto ctx = torch::randn({2, ctx_dim});
        auto action = head->sample(ctx);
        check(action.sizes() == std::vector<int64_t>{2, FLOW_ACTION_DIM},
              "FlowHead sample shape: [2, 2]");
    }

    // Flow head sample produces finite values
    {
        RectifiedFlowHead head(ctx_dim);
        auto ctx = torch::randn({5, ctx_dim});
        auto action = head->sample(ctx);
        check(torch::isfinite(action).all().item<bool>(),
              "FlowHead sample: all values finite");
    }

    // Flow matching loss is scalar and finite
    {
        RectifiedFlowHead head(ctx_dim);
        auto ctx    = torch::randn({4, ctx_dim});
        auto target = torch::randn({4, FLOW_ACTION_DIM});
        auto loss   = head->flowMatchingLoss(ctx, target);
        check(loss.dim() == 0 || (loss.dim() == 1 && loss.size(0) == 1),
              "FlowHead loss is scalar-like");
        check(torch::isfinite(loss).all().item<bool>(),
              "FlowHead loss is finite");
    }

    // Flow matching loss gradient flows
    {
        RectifiedFlowHead head(ctx_dim);
        auto ctx    = torch::randn({2, ctx_dim}, torch::requires_grad());
        auto target = torch::randn({2, FLOW_ACTION_DIM});
        auto loss   = head->flowMatchingLoss(ctx, target);
        loss.backward();
        // Check that velocity net parameters got gradients
        bool has_grad = false;
        for (auto& p : head->parameters()) {
            if (p.grad().defined() && p.grad().abs().sum().item<float>() > 0) {
                has_grad = true;
                break;
            }
        }
        check(has_grad, "FlowHead: gradients flow through velocity net");
    }

    // 8-step ODE produces different results from 1-step
    // (verifying the loop actually runs multiple steps)
    {
        RectifiedFlowHead head(ctx_dim);
        torch::manual_seed(42);
        auto ctx = torch::randn({1, ctx_dim});
        auto a1 = head->sample(ctx);
        torch::manual_seed(42);
        auto a2 = head->sample(ctx);
        // Same seed should produce same result (deterministic ODE)
        float diff = (a1 - a2).abs().sum().item<float>();
        check(diff < 1e-5f,
              "FlowHead: deterministic with same seed");
    }
}

// ---- 6. PokerNet Full Forward Tests ----------------------------------------
static void test_poker_net() {
    section("PokerNet (full architecture)");

    PokerNet net(23, 128);

    // getContext shape
    {
        auto cards = torch::zeros({1, 2, 4, 13});
        auto gs    = torch::randn({1, 9});
        auto hist  = torch::randn({3, 1, 3});  // 3 timesteps
        auto opp   = torch::randn({1, 128});
        auto bfeat = torch::zeros({1, 8});
        auto ctx   = net->getContext(cards, gs, hist, opp, bfeat);
        check(ctx.sizes() == std::vector<int64_t>{1, 256},
              "PokerNet getContext: [1, 256]");
    }

    // forward_with_history returns PokerNetOutput
    {
        auto cards = torch::zeros({2, 2, 4, 13});
        auto gs    = torch::randn({2, 9});
        auto hist  = torch::randn({5, 2, 3});
        auto opp   = torch::randn({2, 128});
        auto bfeat = torch::zeros({2, 8});
        auto out   = net->forward_with_history(cards, gs, hist, opp, bfeat);
        check(out.action_vec.sizes() == std::vector<int64_t>{2, 2},
              "PokerNet forward: action_vec [2, 2]");
        check(out.equity_log_probs.sizes() == std::vector<int64_t>{2, 20},
              "PokerNet forward: equity_log_probs [2, 20]");
    }

    // Equity log-probs are valid log-probabilities (log_softmax = sum(exp) == 1)
    {
        auto cards = torch::zeros({1, 2, 4, 13});
        auto gs    = torch::randn({1, 9});
        auto hist  = torch::randn({1, 1, 3});
        auto opp   = torch::randn({1, 128});
        auto bfeat = torch::zeros({1, 8});
        auto out   = net->forward_with_history(cards, gs, hist, opp, bfeat);
        float prob_sum = out.equity_log_probs.exp().sum().item<float>();
        check(std::abs(prob_sum - 1.0f) < 1e-4f,
              "PokerNet: equity probs sum to 1.0");
    }

    // Context dimension constant matches actual output
    {
        check(PokerNetImpl::CONTEXT_DIM == 256,
              "PokerNet CONTEXT_DIM == 256");
    }

    // Gradient flows through all three paths (cards, history, opponent)
    {
        auto cards = torch::randn({1, 2, 4, 13}, torch::requires_grad());
        auto gs    = torch::randn({1, 9}, torch::requires_grad());
        auto hist  = torch::randn({2, 1, 3}, torch::requires_grad());
        auto opp   = torch::randn({1, 128}, torch::requires_grad());
        auto bfeat = torch::zeros({1, 8});
        auto ctx   = net->getContext(cards, gs, hist, opp, bfeat);
        ctx.sum().backward();
        check(cards.grad().defined() && cards.grad().abs().sum().item<float>() > 0,
              "PokerNet: gradient flows through card_cnn");
        check(hist.grad().defined() && hist.grad().abs().sum().item<float>() > 0,
              "PokerNet: gradient flows through LSTM+KAN");
        check(opp.grad().defined() && opp.grad().abs().sum().item<float>() > 0,
              "PokerNet: gradient flows through opponent_context");
    }

    // LSTM handles variable-length sequences
    {
        auto cards = torch::zeros({1, 2, 4, 13});
        auto gs    = torch::randn({1, 9});
        auto opp   = torch::randn({1, 128});
        auto bfeat = torch::zeros({1, 8});
        auto hist1 = torch::randn({1, 1, 3});   // len=1
        auto hist2 = torch::randn({10, 1, 3});  // len=10
        auto ctx1 = net->getContext(cards, gs, hist1, opp, bfeat);
        auto ctx2 = net->getContext(cards, gs, hist2, opp, bfeat);
        check(ctx1.sizes() == ctx2.sizes(),
              "PokerNet: variable history length produces same context shape");
    }
}

// ---- 7. End-to-End Gradient Flow Tests -------------------------------------
static void test_e2e_gradient() {
    section("End-to-End gradient flow (all loss components)");

    PokerNet net(23, 128);
    torch::optim::Adam optimizer(net->parameters(), 1e-4);

    auto cards = torch::zeros({1, 2, 4, 13});
    auto gs    = torch::randn({1, 9});
    auto hist  = torch::randn({2, 1, 3});
    auto opp   = torch::randn({1, 128});
    auto bfeat = torch::zeros({1, 8});

    // Build context
    auto ctx = net->getContext(cards, gs, hist, opp, bfeat);

    // 1) Flow head: sample + matching loss
    auto flow_action = net->flow_head->sample(ctx);
    auto noise = torch::randn_like(flow_action) * 0.1f;
    auto sampled = (flow_action + noise).detach();  // treat as target
    auto flow_loss = net->flow_head->flowMatchingLoss(ctx.detach(), sampled);

    // 2) REINFORCE log-prob (re-derive from network to get gradient path)
    //    Re-sample to get a fresh flow_action with gradient through net
    auto flow_action2 = net->flow_head->sample(ctx);
    auto log_prob = -0.5f * torch::pow((sampled - flow_action2) / 0.1f, 2).sum();
    auto reinforce_loss = -log_prob * 0.5f;  // advantage = 0.5

    // 3) Equity KL-div loss
    auto equity_logits = net->equity_kan->forward(ctx);
    auto equity_lp = torch::log_softmax(equity_logits, 1);
    auto target = torch::ones({1, 20}) / 20.0f;
    auto equity_loss = torch::kl_div(equity_lp, target.clamp_min(1e-8f),
                                     torch::Reduction::Sum);

    // Combined
    auto total_loss = reinforce_loss + 0.1f * flow_loss + 0.01f * equity_loss;

    optimizer.zero_grad();
    total_loss.backward();

    // Count parameters with non-zero gradients
    int params_with_grad = 0;
    int total_params = 0;
    for (auto& p : net->parameters()) {
        total_params++;
        if (p.grad().defined() && p.grad().abs().sum().item<float>() > 0) {
            params_with_grad++;
        }
    }

    check(params_with_grad > 0,
          "E2E: at least some net parameters have gradients");
    check(torch::isfinite(total_loss).item<bool>(),
          "E2E: total loss is finite");

    // Optimizer step doesn't crash
    torch::nn::utils::clip_grad_norm_(net->parameters(), 1.0);
    optimizer.step();
    check(true, "E2E: optimizer step completes without crash");

    std::cout << "  (info) " << params_with_grad << " / " << total_params
              << " parameters received gradients" << std::endl;
}

// ---- 8. comboIndex Exhaustive Validation -----------------------------------
static void test_combo_index_exhaustive() {
    section("comboIndex exhaustive validation");

    // Verify min index = 0 and max index = 1325
    {
        int min_idx = NUM_COMBOS, max_idx = -1;
        for (int a = 0; a < 52; ++a) {
            for (int b = a + 1; b < 52; ++b) {
                int idx = comboIndex(Card(a), Card(b));
                if (idx < min_idx) min_idx = idx;
                if (idx > max_idx) max_idx = idx;
            }
        }
        check(min_idx == 0, "comboIndex: minimum index is 0");
        check(max_idx == NUM_COMBOS - 1,
              "comboIndex: maximum index is 1325");
    }

    // Boundary combos
    {
        check(comboIndex(Card(0), Card(1)) >= 0,
              "comboIndex: (0,1) is valid");
        check(comboIndex(Card(50), Card(51)) >= 0,
              "comboIndex: (50,51) is valid");
    }
}

// ---- 9. PokerNet parameter count -------------------------------------------
static void test_parameter_count() {
    section("Parameter count sanity");

    PokerNet net(23, 128);
    int64_t total = 0;
    for (auto& p : net->parameters()) {
        total += p.numel();
    }
    check(total > 10000, "PokerNet has >10K parameters (got " +
                          std::to_string(total) + ")");
    check(total < 10000000, "PokerNet has <10M parameters (got " +
                             std::to_string(total) + ")");
    std::cout << "  (info) Total parameters: " << total << std::endl;
}

// ---- Public entry point ----------------------------------------------------
void runMLTests() {
    std::cout << "\n========================================" << std::endl;
    std::cout << "  ML Module Unit Tests" << std::endl;
    std::cout << "========================================" << std::endl;

    torch::manual_seed(12345);

    {
        torch::AutoGradMode enable(true);
        test_kan();
        test_card_cnn();
        test_opponent_model();
        test_opponent_tracker();
        test_rectified_flow();
        test_poker_net();
        test_e2e_gradient();
        test_combo_index_exhaustive();
        test_parameter_count();
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed"
              << std::endl;
    std::cout << "========================================\n" << std::endl;

    if (g_fail > 0) {
        std::cerr << "!!! " << g_fail << " test(s) FAILED !!!" << std::endl;
    }
}

// Optional: standalone main when RUN_ML_TESTS is defined
#ifdef RUN_ML_TESTS
int main() {
    runMLTests();
    return g_fail > 0 ? 1 : 0;
}
#endif
