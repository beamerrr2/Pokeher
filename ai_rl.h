#pragma once
#include "ai.h"
#include <torch/torch.h>
#include <memory>
#include <vector>
#include <string>
#include "info.h"
#include "action.h"
#include "converter.h"
#include "poker_net.h"
#include "kan.h"
#include "opponent_model.h"
#include "pokermath.h"

class AIRL: public AI {
public:
    AIRL(PokerNet& n, torch::optim::Optimizer& opt);
    
    // --- Overrides for the AI Interface ---
    Action doTurn(const Info& info) override;
    void onEvent(const Event& event) override;
    std::string getAIName() override;
    bool boastCards(const Info& info) override;
    bool wantsToLeave(const Info& info) override;

    // --- Helper Methods ---
    void reset_history();
    void add_to_history(int cmd, float amt, int pos);
    torch::Tensor history_to_tensor();

private:
    PokerNet& net;
    torch::optim::Optimizer& optimizer;

    // ----------------------------------------------------------------
    // REINFORCE training state
    // ----------------------------------------------------------------
    float initial_stack    = 0.0f;   // stack at E_NEW_DEAL / first doTurn
    float reward_baseline  = 0.0f;   // running mean of rewards (variance reduction)
    int   chips_won_this_hand = 0;   // accumulated from E_WIN events
    std::string my_name;             // learned from first doTurn (info.getYou().getName())
    bool  name_set = false;
    static constexpr float GAMMA    = 0.99f;   // discount factor
    static constexpr float BUY_IN   = 1000.0f; // for reward normalization

    // ----------------------------------------------------------------
    // Opponent belief tracker (Denoising AE, 1326→64 latent)
    // ----------------------------------------------------------------
    OpponentTracker opp_tracker;

    // ----------------------------------------------------------------
    // B-Spline KAN drift tracker
    // drift_kan lives on net (registered module, trains end-to-end).
    // current_emb / prev_emb are stored here for the between-hand delta.
    // ----------------------------------------------------------------
    torch::Tensor current_emb;   // set each doTurn via net->drift_kan
    torch::Tensor prev_emb;      // snapshot at previous E_NEW_DEAL (detached)
    bool has_prev_emb = false;
    int  hand_count   = 0;
    
    std::shared_ptr<ActionNode> history_head;
    std::shared_ptr<ActionNode> history_tail;
    std::vector<Card> last_board_cards;  // current board (for opponent range updates)
    
    struct Experience {
        torch::Tensor log_prob;          // Gaussian log_prob of exploration noise
        torch::Tensor context;           // [1, 224] for flow matching loss
        torch::Tensor sampled_action;    // [1, 2]  post-LoRA action (REINFORCE target)
        torch::Tensor flow_target_2d;    // [1, 2]  pre-LoRA baseline (flow matching target)
        torch::Tensor equity_log_probs;  // [1, 20] predicted equity distribution
        float target_equity;             // raw equity for target histogram
        float stack;
        int   street;                    // 0=preflop, 1=flop, 2=turn/river
    };

    // Per-street EMA advantage (branch activation tracking)
    float branch_return[3] = {0.0f, 0.0f, 0.0f};
    std::vector<Experience> hand_experiences;
};
