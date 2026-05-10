#pragma once
#include <memory>
#include <torch/torch.h>
#include "info.h"
#include "action.h"
#include "card.h"


struct ActionNode {
    int command;
    float amount_norm;
    int player_pos;
    std::shared_ptr<ActionNode> next;

    ActionNode(int cmd, float amt, int pos) 
        : command(cmd), amount_norm(amt), player_pos(pos), next(nullptr) {}
}; // end of actionnode


class TensorConverter {
public:
    // 4 (Hole Cards) + 10 (Board) + 9 (Game State) = 23 Floats
    // pot, stack, callAmt, wager, position, potEquity, potOdds%, mRatio, numActive
    static constexpr const int INPUT_SIZE = 23;

    // Number of non-card game-state features (pot, stack, call, wager, pos, equity, odds%, m, active)
    static constexpr const int GAME_STATE_SIZE = 9;

    // --- Legacy flat tensor (kept for drift_kan compatibility) ---
    static torch::Tensor infoToTensor(const Info& info);

    // --- New split representation for CNN + KAN pipeline ---
    // Returns a [1, 2, 4, 13] binary tensor:
    //   channel 0 = hole cards (1.0 at [suit][rank-2] positions)
    //   channel 1 = board cards
    static torch::Tensor infoToCardMatrix(const Info& info);

    // Returns a [1, 9] tensor of non-card game-state features
    static torch::Tensor infoToGameState(const Info& info);

    // Returns a [1, 8] tensor of board texture features:
    //   [flush_draw, two_flush, straight_draw, paired, high_card_ratio,
    //    num_board_cards/5, board_wetness, suitedness_score]
    static torch::Tensor boardToFeatures(const Info& info);

    // Converts an existing Action (from AISmart) into a Target Vector (x, y)
    // Used for Imitation Learning (Training Phase)
    static torch::Tensor actionToTarget(const Action& action, const Info& info);

    // Converts the NN's Output Vector (x, y) back into a valid Poker Action
    // Used for Gameplay (Inference Phase)
    static Action vectorToAction(const Info& info, float x, float y);

private:
    // Helper to normalize card ranks (2-14 -> 0-1) and suits (0-3 -> 0-1)
    static void encodeCard(const Card& c, std::vector<float>& features);
    static void encodeEmptyCard(std::vector<float>& features);

    // Helper to set a 1.0 in a 4×13 matrix at the card's (suit, rank-2) position
    static void setCardInMatrix(float* matrix, const Card& c);
};

class GraphConverter {
public:
    // converts the shared_ptr list into a sequence tensor for the RNN
    static torch::Tensor historyToTensor(std::shared_ptr<ActionNode> head) {
        std::vector<float> data;
        int len = 0;
        auto curr = head;
        while (curr) {
            data.push_back((float)curr->command / 3.0f);
            data.push_back(curr->amount_norm);
            data.push_back((float)curr->player_pos / 9.0f);
            len++;
            curr = curr->next;
        }
        if (len == 0) return torch::zeros({1, 1, 3});
        return torch::from_blob(data.data(), {len, 1, 3}, torch::kFloat).clone();
    } // end of historytotensor
};
