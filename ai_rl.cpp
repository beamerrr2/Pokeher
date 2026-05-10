#include "ai_rl.h"
#include "converter.h" 
#include "info.h"
#include "event.h"
#include <torch/torch.h>
#include <cstdio>
#include <cmath>
#include <algorithm>

AIRL::AIRL(PokerNet& n, torch::optim::Optimizer& opt) 
  : net(n), optimizer(opt) 
{
  reset_history();
} // end of constructor

void AIRL::reset_history() 
{
  history_head = nullptr;
  history_tail = nullptr;
  hand_experiences.clear();
  chips_won_this_hand = 0;
} // end of reset_history

void AIRL::add_to_history(int cmd, float amt, int pos) 
{
  auto new_node = std::make_shared<ActionNode>(cmd, amt, pos);
  if (!history_head) {
    history_head = new_node;
    history_tail = new_node;
  } else {
    history_tail->next = new_node;
    history_tail = new_node;
  }
} // end of add_to_history


torch::Tensor AIRL::history_to_tensor() 
{
  std::vector<float> data;
  int len = 0;
  auto curr = history_head;
  while (curr) {
    data.push_back((float)curr->command / 3.0f);
    data.push_back(curr->amount_norm);
    data.push_back((float)curr->player_pos / 9.0f);
    len++;
    curr = curr->next;
  }
  
  if (len == 0) return torch::zeros({1, 1, 3});
  return torch::from_blob(data.data(), {len, 1, 3}, torch::kFloat).clone();
}

Action AIRL::doTurn(const Info& info) 
{
  // ---- Learn our player name on first call (needed for E_WIN matching) ----
  if (!name_set) {
    my_name = info.getYou().getName();
    name_set = true;
    initial_stack = (float)info.getStack() + (float)info.getWager();
  }

  // ---- Build input tensors ------------------------------------------------
  torch::Tensor card_matrix = TensorConverter::infoToCardMatrix(info);  // [1, 2, 4, 13]
  torch::Tensor game_state  = TensorConverter::infoToGameState(info);   // [1, 9]

  // ---- KAN internal drift tracking (grad flows — drift_kan is on net) -----
  torch::Tensor flat_state = TensorConverter::infoToTensor(info);        // [1, 23]
  current_emb = net->drift_kan->forward(flat_state);                     // [1, 16]

  // between-hand delta: how much did the game state shift since last deal?
  torch::Tensor drift_vec = has_prev_emb
      ? (current_emb - prev_emb.detach())   // gradient flows through current_emb only
      : torch::zeros_like(current_emb);     // first hand: no drift yet

  if (has_prev_emb && hand_count % 10 == 0) {
    auto drift = computeKANDrift(current_emb, prev_emb);
    printf("[KAN DRIFT] hand=%-4d total=%.4f  belief=%.4f  behavior=%.4f%s\n",
           hand_count, drift.total_drift, drift.belief_drift, drift.behavior_drift,
           drift.insight.c_str());
  }

  // ---- Opponent belief latent (from denoising AE) -------------------------
  torch::Tensor hist       = history_to_tensor();
  torch::Tensor opp        = opp_tracker.getLatentBelief();          // [1, 128]
  torch::Tensor board_feat = TensorConverter::boardToFeatures(info); // [1, 8]

  // ---- Build context (shared by flow head + equity head) ------------------
  torch::Tensor ctx = net->getContext(card_matrix, game_state, hist, opp, board_feat); // [1, 256]

  // ---- Determine current street (0=preflop, 1=flop, 2=turn/river) --------
  int street = (info.boardCards.size() == 0) ? 0 :
               (info.boardCards.size() == 3) ? 1 : 2;

  // ---- Rectified Flow: sample full 3-street plan [1, 6] ------------------
  // Layout: [x_pre, y_pre, x_flop, y_flop, x_turn, y_turn]
  torch::Tensor flow_action = net->flow_head->sample(ctx);   // [1, 6]

  // ---- Capture pre-LoRA 2D slice as flow matching target -----------------
  // The velocity net (ctx-only) cannot see drift_vec, so we train it to
  // reproduce the baseline plan.  LoRA is an execution-time adaptation only.
  auto flow_2d_pre_lora = flow_action.slice(/*dim=*/1, street * 2, street * 2 + 2)
                              .detach().clone();  // [1, 2]  no grad, no LoRA shift

  // ---- LoRA drift adapter: shift plan toward opponent-exploiting actions --
  // Clamp drift_vec to [-0.5, 0.5] before LoRA: harmonic basis produces
  // embedding deltas ~4x larger than B-spline, so unclamped drift_vec would
  // over-scale the LoRA shift and dominate the flow head output.
  drift_vec = drift_vec.clamp(-0.5f, 0.5f);
  flow_action = net->applyLoRA(flow_action, drift_vec);      // [1, 6] adapted

  // ---- Extract this street's 2D pair (gradient flows via .slice) ---------
  auto flow_2d = flow_action.slice(/*dim=*/1, street * 2, street * 2 + 2);  // [1, 2]

  // ---- KAN equity histogram prediction -----------------------------------
  auto equity_logits = net->equity_kan->forward(ctx);                       // [1, 20]
  auto equity_lp = torch::log_softmax(equity_logits, /*dim=*/1);           // [1, 20]

  // ---- Compute target equity (Monte Carlo, small sample for speed) --------
  float target_equity = 0.5f;  // fallback
  {
    const auto& holeCards = info.getHoleCards();
    const auto& boardCards = info.boardCards;
    int numOpp = std::max(1, info.getNumActivePlayers() - 1);
    if ((int)holeCards.size() == 2) {
      target_equity = (float)getPotEquity(holeCards, boardCards, numOpp, /*samples=*/200);
    }
  }

  // ---- Pot-odds + stack-depth-aware equity gate --------------------------
  //   Base edge buffer: 5% (prevents marginal calls)
  //   Stack-commitment multiplier: edge buffer scales with call_frac so that:
  //     - 25% stack commit: required = breakeven + 10%  (cautious)
  //     - 50% stack commit: required = breakeven + 15%  (solid hand needed)
  //     - 100% stack commit (all-in): required = breakeven + 25%
  //       → equal-pot all-in (BE=50%) requires 75% equity to call
  //   This stops the bot calling off 240k stacks with flush+top-pair (65%)
  //   when AISmart holds a full house.
  float call_amount_f  = (float)info.getCallAmount();
  float current_pot_f  = (float)info.getPot();
  float stack_f        = (float)info.getStack();
  float breakeven_eq   = (current_pot_f + call_amount_f > 0.0f)
      ? call_amount_f / (current_pot_f + call_amount_f)
      : 0.0f;
  // Fraction of current stack being committed (0=free, 1=all-in)
  float call_frac = (call_amount_f > 0.0f && stack_f > 0.0f)
      ? std::min(1.0f, call_amount_f / stack_f)
      : 0.0f;
  float edge_buffer = 0.05f + 0.20f * call_frac;
  float required_call_equity = std::max(0.52f, breakeven_eq + edge_buffer);
  // Reverse implied odds: large absolute call sizes signal opponent holds near-nuts.
  // AISmart won't shove 313x buy-in without the nut flush/full house. MC equity
  // vs random range (K-high flush = 85%) is misleading in these spots.
  float call_buyin_mult = call_amount_f / BUY_IN;
  if (call_buyin_mult > 10.0f) {
      required_call_equity = std::max(required_call_equity, 0.90f);
  } else if (call_buyin_mult > 3.0f) {
      required_call_equity = std::max(required_call_equity, 0.82f);
  }
  if (target_equity < required_call_equity) {
    flow_2d = torch::tensor({{0.0f, 1.0f}});   // fold: stake size not warranted
  } else if (target_equity < 0.52f) {
    flow_2d = torch::tensor({{-1.0f, 0.0f}}); // call: marginal edge, stay passive
  }
  // > 52%: flow head decides — sufficient edge to consider raising

  // Preflop opening raise floor: REINFORCE collapsed PFR to 1.85% (local optimum).
  // Hands >62% equity when opening (free/SB-complete, no board) always raise.
  // 62% includes: AA/KK/QQ/JJ/TT/99 + AKo/AKs/AQo/AQs/AJs/AJo/KQs (~10% of hands).
  if (info.boardCards.empty()
      && call_amount_f <= (float)info.getBigBlind()
      && target_equity > 0.62f
      && target_equity >= required_call_equity) {
    flow_2d = torch::tensor({{1.0f, 0.5f}});   // raise zone: x>0 low angle = raise
  }

  // 3Bet suppressor: flow head over-learned raising (PFR 32% = VP$IP).
  // Facing a preflop raise, only re-raise with premium hands (>65% equity).
  // Below 65%, call-or-fold per the equity gate; do not inflate 3Bet%.
  if (info.boardCards.empty()
      && call_amount_f > (float)info.getBigBlind() * 1.5f
      && target_equity < 0.65f
      && target_equity >= required_call_equity) {
    flow_2d = torch::tensor({{-1.0f, 0.0f}});  // call: not strong enough to 3Bet
  }

  // Post-flop aggression gate: AF=5.35 is too high (target ~2.0).
  // Only raise post-flop with strong hands; marginal equity calls, doesn't build pots.
  if (!info.boardCards.empty()
      && target_equity < 0.70f) {
    auto x_val = flow_2d[0][0].item<float>();
    if (x_val > 0.3f) {  // flow head wants to raise
      flow_2d = torch::tensor({{-1.0f, 0.0f}});  // call instead
    }
  }

  // ---- Add small Gaussian exploration noise (for REINFORCE) ---------------
  float noise_scale = 0.1f;
  auto noise = torch::randn_like(flow_2d) * noise_scale;
  // Detach sampled_action: flow_2d (slice of flow_action) keeps its gradient path.
  auto sampled_action = (flow_2d + noise).detach();  // [1, 2]

  // ---- Log-prob of Gaussian policy (2D executed pair only) ----------------
  // Normalization constants dropped: they don't affect network gradients but
  // make log_prob positive for σ<0.4, which inverts the REINFORCE loss sign
  // and trains the policy backwards. Squared term only keeps log_prob ≤ 0.
  auto log_prob = -0.5f * torch::pow((sampled_action - flow_2d) / noise_scale, 2).sum();

  // ---- Store experience ---------------------------------------------------
  hand_experiences.push_back({
    log_prob,
    ctx.detach(),                // detached: flow loss recomputes velocity
    sampled_action,              // [1, 2] post-LoRA, already detached above
    flow_2d_pre_lora,            // [1, 2] pre-LoRA baseline for flow matching target
    equity_lp,                   // NOT detached: KL-div backprops through equity_kan
    target_equity,
    (float)info.getStack(),
    street                       // which 2D pair was executed this step
  });

  return TensorConverter::vectorToAction(
    info, sampled_action[0][0].item<float>(), sampled_action[0][1].item<float>());
} // end of doturn


void AIRL::onEvent(const Event& event) {
    // ---- Track action history for LSTM ------------------------------------
    if (event.type == E_RAISE || event.type == E_CALL ||
        event.type == E_CHECK || event.type == E_FOLD) {
        add_to_history((int)event.type, (float)event.chips / 100.0f, 0);

        // Update opponent range (skip our own actions)
        if (name_set && event.player != my_name) {
            // Approximate pot odds — use 0.5 as default since we don't
            // have the full pot info in events; a real impl would track this
            float pot_odds_est = 0.33f;
            opp_tracker.updateRangeFromAction(
                event.type, pot_odds_est, last_board_cards);
        }
    }

    // ---- Track board cards for opponent range updates ----------------------
    if (event.type == E_FLOP) {
        last_board_cards.clear();
        last_board_cards.push_back(event.card1);
        last_board_cards.push_back(event.card2);
        last_board_cards.push_back(event.card3);
    }
    if (event.type == E_TURN) {
        last_board_cards.clear();
        last_board_cards.push_back(event.card1);
        last_board_cards.push_back(event.card2);
        last_board_cards.push_back(event.card3);
        last_board_cards.push_back(event.card4);
    }
    if (event.type == E_RIVER) {
        last_board_cards.clear();
        last_board_cards.push_back(event.card1);
        last_board_cards.push_back(event.card2);
        last_board_cards.push_back(event.card3);
        last_board_cards.push_back(event.card4);
        last_board_cards.push_back(event.card5);
    }

    // ---- Record opponent showdown for AE training -------------------------
    if (event.type == E_PLAYER_SHOWDOWN) {
        if (name_set && event.player != my_name) {
            opp_tracker.recordShowdown(event.card1, event.card2);
        }
    }

    // ---- Track win events for reward computation --------------------------
    if (event.type == E_WIN) {
        if (name_set && event.player == my_name) {
            chips_won_this_hand += event.chips;
        }
    }

    // ---- New deal: snapshot drift, record initial stack, reset state -------
    if (event.type == E_NEW_DEAL) {
        if (current_emb.defined()) {
            prev_emb     = current_emb.clone();
            has_prev_emb = true;
        }
        hand_count++;
        reset_history();
        last_board_cards.clear();
        opp_tracker.resetRange();
        name_set = false;  // will re-learn on next doTurn
    }

    // ======================================================================
    // REINFORCE + Flow Matching + Equity KL-div  (end of hand update)
    // ======================================================================
    if (event.type == E_POT_DIVISION) {
        if (hand_experiences.empty()) return;

        // ---- Compute reward ------------------------------------------------
        float final_stack = hand_experiences.back().stack + (float)chips_won_this_hand;
        // Clamp to [-2, 2]: ±5 still produced drift=10 after 240k pots.
        // ±2 = 2x buy-in variance, sufficient signal while keeping REINFORCE
        // loss small enough to prevent KAN weight explosion after big pots.
        float reward = std::clamp((final_stack - initial_stack) / BUY_IN, -2.0f, 2.0f);

        // ---- Update running baseline (exponential moving average) ----------
        reward_baseline = 0.95f * reward_baseline + 0.05f * reward;
        float advantage = reward - reward_baseline;

        // ---- Compute discounted returns and policy loss --------------------
        int n = (int)hand_experiences.size();
        std::vector<float> returns(n, 0.0f);
        float G = advantage;
        for (int i = n - 1; i >= 0; --i) {
            returns[i] = G;
            G *= GAMMA;
        }

        // ---- Soft confidence bonus -------------------------------------------
        for (int i = 0; i < n; ++i) {
            const auto& exp = hand_experiences[i];
            int target_bin = std::clamp(
                (int)(exp.target_equity * (float)NUM_EQUITY_BUCKETS),
                0, NUM_EQUITY_BUCKETS - 1);
            float confidence = std::exp(
                exp.equity_log_probs[0][target_bin].item<float>());  // prob in [0,1]
            returns[i] += 0.5f * confidence;
        }

        // ---- Equity-certainty return modulation ----------------------------
        // Strong equity → boosted return; weak equity → penalised return,
        // regardless of chip outcome. Breaks blind-steal local optimum.
        // Weight raised 0.4 → 1.0: at eq=0.28, penalty = 0.44 × 1.0 = 0.44
        // which now dominates a typical +0.3 blind-steal advantage.
        for (int i = 0; i < n; ++i) {
            float eq        = hand_experiences[i].target_equity;
            float certainty = std::abs(eq - 0.5f) * 2.0f;  // 0=coin-flip → 1=certain
            float direction = (eq > 0.5f) ? 1.0f : -1.0f;  // +1 ahead, -1 behind
            returns[i] += certainty * direction * 1.0f;
        }

        // ---- Find winning branch (highest EMA advantage) -------------------
        // The street whose past actions won the most chips gets 1.5x flow-
        // matching weight -- its output-slice parameters update faster, making
        // its learned trajectories the default for the next set of hands.
        int winning_branch = 0;
        for (int b = 1; b < 3; b++) {
            if (branch_return[b] > branch_return[winning_branch]) winning_branch = b;
        }

        // ---- Update per-street EMA with this hand's advantage ---------------
        bool branch_seen[3] = {false, false, false};
        for (const auto& xp : hand_experiences) branch_seen[xp.street] = true;
        for (int b = 0; b < 3; b++) {
            if (branch_seen[b])
                branch_return[b] = 0.9f * branch_return[b] + 0.1f * advantage;
        }

        // ---- Accumulate three loss components ------------------------------
        torch::Tensor reinforce_loss = torch::zeros({1});
        torch::Tensor flow_loss      = torch::zeros({1});
        torch::Tensor equity_loss    = torch::zeros({1});

        for (int i = 0; i < n; ++i) {
            const auto& exp = hand_experiences[i];

            // 1) REINFORCE policy gradient: -log_prob * discounted return
            reinforce_loss = reinforce_loss + (-exp.log_prob * returns[i]);

            // 2) Street-aware flow matching: winning branch gets 1.5x gradient
            //    signal; other branches get 0.8x (gently de-emphasised).
            //    Uses pre-LoRA baseline as target so that the velocity net only
            //    learns ctx→plan; LoRA adapts on top at inference time.
            float branch_w = (exp.street == winning_branch) ? 1.5f : 0.8f;
            flow_loss = flow_loss + branch_w *
                net->flow_head->flowMatchingLoss(exp.context, exp.flow_target_2d, exp.street);

            // 3) Equity KL-divergence auxiliary loss
            //    Target: soft histogram centered on target_equity bin
            {
                auto target_hist = torch::zeros({1, NUM_EQUITY_BUCKETS});
                int center_bin = (int)(exp.target_equity * (float)NUM_EQUITY_BUCKETS);
                center_bin = std::clamp(center_bin, 0, NUM_EQUITY_BUCKETS - 1);

                // Triangular kernel: [0.1, 0.2, 0.4, 0.2, 0.1] around center
                float kernel[5] = {0.05f, 0.15f, 0.60f, 0.15f, 0.05f};
                for (int k = -2; k <= 2; ++k) {
                    int bin = center_bin + k;
                    if (bin >= 0 && bin < NUM_EQUITY_BUCKETS)
                        target_hist[0][bin] = kernel[k + 2];
                }
                // Normalize (may not sum to 1 at edges)
                target_hist = target_hist / target_hist.sum();

                // KL(target || predicted): clamp target to avoid log(0) NaN
                // Use Reduction::Mean (÷20 bins) — Sum was producing eq_loss>30 → NaN gradients.
                auto safe_target = target_hist.clamp_min(1e-8f);
                equity_loss = equity_loss +
                    torch::kl_div(exp.equity_log_probs,
                                  safe_target,
                                  torch::Reduction::Mean);
            }
        }

        // Average over experiences
        float inv_n = 1.0f / (float)n;
        flow_loss   = flow_loss * inv_n;
        equity_loss = equity_loss * inv_n;

        // ---- Combined loss with weighting ----------------------------------
        // REINFORCE (primary) + 0.1 * flow matching + 0.25 * equity KL
        // Equity KL raised to 0.25 so spline knots learn MC equity directly.
        static constexpr float FLOW_WEIGHT   = 0.1f;
        static constexpr float EQUITY_WEIGHT = 0.05f;

        torch::Tensor total_loss = reinforce_loss
                                 + FLOW_WEIGHT   * flow_loss
                                 + EQUITY_WEIGHT * equity_loss;

        // ---- Backward pass and optimizer step ------------------------------
        optimizer.zero_grad();
        total_loss.backward();
        // Guard against NaN/Inf — clip_grad_norm_ does NOT sanitise NaN.
        // Writing NaN into weights corrupts the harmonic KAN → drift explosions.
        bool has_nan_grad = false;
        for (auto& p : net->parameters()) {
            if (p.grad().defined() && !p.grad().isfinite().all().item<bool>()) {
                has_nan_grad = true;
                break;
            }
        }
        if (!has_nan_grad) {
            torch::nn::utils::clip_grad_norm_(net->parameters(), 1.0);
            optimizer.step();
        } else if (hand_count % 50 == 0) {
            printf("[RL UPDATE] WARNING: NaN/Inf gradients at hand=%d — step skipped\n",
                   hand_count);
        }

        // ---- Logging -------------------------------------------------------
        if (hand_count % 50 == 0) {
            printf("[RL UPDATE] hand=%-4d  reward=%+.4f  adv=%+.4f  "
                   "rl_loss=%.4f  flow_loss=%.4f  eq_loss=%.4f  n=%d\n",
                   hand_count, reward, advantage,
                   reinforce_loss.item<float>(),
                   flow_loss.item<float>(),
                   equity_loss.item<float>(), n);
        }

        // ---- Train opponent AE every 256 hands -----------------------------
        if (hand_count % 256 == 0) {
            opp_tracker.trainAE(3);
        }

        // ---- Clear experiences for next hand -------------------------------
        hand_experiences.clear();
        chips_won_this_hand = 0;
    }
}

std::string AIRL::getAIName() {
    return "GraphRL_Bot";
}

bool AIRL::boastCards(const Info& info) {
    return false;
}

bool AIRL::wantsToLeave(const Info& info) {
    return false;
}
