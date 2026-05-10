#include "converter.h"
#include <cmath>
#include <algorithm>
#include "action.h"
#include "info.h"
// helper to normalize money values by the big blind

const double pi = 3.1415926535;

float normalize(int value, int big_blind)
{
  if (big_blind == 0) return 0.0f;
  // Cap at 200x BB — without this, normalize(360k, 10)=36,000 flows into
  // CardCNN linear layers and drives KAN weights to ~1500 (drift explosion).
  return std::min((float)value / (float)big_blind, 200.0f);
} // end of normalize

void TensorConverter::encodeCard(const Card& c, std::vector<float>& features)
{
  // normalize rank 2-14 to 0.0-1.0 and suit 0-3 to 0.0-1.0
  features.push_back((c.value - 2.0f) / 12.0f);
  features.push_back((float)c.suit / 3.0f);
} // end of encodecard

void TensorConverter::encodeEmptyCard(std::vector<float>& features)
{
  features.push_back(-1.0f);
  features.push_back(-1.0f);
} // end of encodeemptycard

torch::Tensor TensorConverter::infoToTensor(const Info& info)
{
  std::vector<float> features;
  // expanded input size to include equity and m-ratio
  // total size: 4 (hole) + 10 (board) + 9 (stats) = 23
  features.reserve(23);

  int bb = info.getBigBlind();

  //  hole cards
  const auto& hole = info.getHoleCards();
  if (hole.size() >= 2)
  {
    encodeCard(hole[0], features);
    encodeCard(hole[1], features);
  }
  else
  {
    encodeEmptyCard(features);
    encodeEmptyCard(features);
  }

  //  board cards
  for (int i = 0; i < 5; ++i)
  {
    if (i < (int)info.boardCards.size())
    {
      encodeCard(info.boardCards[i], features);
    }
    else
    {
      encodeEmptyCard(features);
    }
  }

  //  game state and mathematical features
  features.push_back(normalize(info.getPot(), bb));
  features.push_back(normalize(info.getStack(), bb));
  features.push_back(normalize(info.getCallAmount(), bb));
  features.push_back(normalize(info.getWager(), bb));
  
  // normalized position 0 to 1
  float pos = (float)info.getPosition() / (float)std::max(1, info.getNumPlayers() - 1);
  features.push_back(pos);

  // use oopoker built in math for better learning
  features.push_back((float)info.getPotEquity());
  features.push_back((float)info.getPotOddsPercentage());
  features.push_back((float)info.getMRatio() / 50.0f); // cap m-ratio at 50 for normalization
  features.push_back((float)info.getNumActivePlayers() / 9.0f);

  return torch::from_blob(features.data(), {1, 23}, torch::kFloat).clone();
} // end of infototensor

// ---------------------------------------------------------------------------
// setCardInMatrix  –  place a 1.0 at grid position [suit][rank-2]
// matrix points to a flat 4×13 = 52-element array
// ---------------------------------------------------------------------------
void TensorConverter::setCardInMatrix(float* matrix, const Card& c)
{
  if (!c.isValid()) return;
  int suit = static_cast<int>(c.getSuit());   // 0-3
  int rank = c.getValue() - 2;                // 0-12  (2→0, Ace→12)
  if (suit >= 0 && suit < 4 && rank >= 0 && rank < 13)
    matrix[suit * 13 + rank] = 1.0f;
} // end of setCardInMatrix

// ---------------------------------------------------------------------------
// infoToCardMatrix  –  [1, 2, 4, 13] binary tensor
//   channel 0 = hole cards
//   channel 1 = board cards
// ---------------------------------------------------------------------------
torch::Tensor TensorConverter::infoToCardMatrix(const Info& info)
{
  // 2 channels × 4 suits × 13 ranks = 104 floats, all zeros initially
  float data[2 * 4 * 13] = {0.0f};

  // Channel 0: hole cards
  const auto& hole = info.getHoleCards();
  if (hole.size() >= 2) {
    setCardInMatrix(&data[0], hole[0]);
    setCardInMatrix(&data[0], hole[1]);
  }

  // Channel 1: board cards
  float* board_channel = &data[4 * 13];  // offset to channel 1
  for (size_t i = 0; i < info.boardCards.size(); ++i) {
    setCardInMatrix(board_channel, info.boardCards[i]);
  }

  return torch::from_blob(data, {1, 2, 4, 13}, torch::kFloat).clone();
} // end of infoToCardMatrix

// ---------------------------------------------------------------------------
// infoToGameState  –  [1, 9] tensor of non-card numerical features
//   [pot, stack, callAmt, wager, position, potEquity, potOdds%, mRatio, numActive]
// ---------------------------------------------------------------------------
torch::Tensor TensorConverter::infoToGameState(const Info& info)
{
  int bb = info.getBigBlind();
  float pos = (float)info.getPosition() / (float)std::max(1, info.getNumPlayers() - 1);

  float features[9] = {
    normalize(info.getPot(), bb),
    normalize(info.getStack(), bb),
    normalize(info.getCallAmount(), bb),
    normalize(info.getWager(), bb),
    pos,
    (float)info.getPotEquity(),
    (float)info.getPotOddsPercentage(),
    (float)info.getMRatio() / 50.0f,
    (float)info.getNumActivePlayers() / 9.0f
  };

  return torch::from_blob(features, {1, 9}, torch::kFloat).clone();
} // end of infoToGameState

torch::Tensor TensorConverter::actionToTarget(const Action& action, const Info& info)
{
  float x = 0.0f, y = 0.0f;

  // mapping: fold = up, call/check = left, raise = right
  switch (action.command)
  {
    case A_FOLD:
      x = 0.0f; y = 1.0f;
      break;
    case A_CHECK:
    case A_CALL:
      x = -1.0f; y = 0.0f;
      break;
    case A_RAISE:
      x = 1.0f;
      // use y to represent raise sizing relative to stack
      // this teaches the network sizing during imitation
      float total_stack = (float)info.getStack();
      y = (total_stack > 0) ? (float)action.amount / total_stack : 0.0f;
      break;
  }

  float target[] = {x, y};
  return torch::from_blob(target, {1, 2}, torch::kFloat).clone();
} // end of actiontotarget

torch::Tensor TensorConverter::boardToFeatures(const Info& info)
{
    const auto& board = info.boardCards;
    int n = (int)board.size();

    int suit_count[4] = {0, 0, 0, 0};
    int rank_count[13] = {};
    int ranks[5] = {};

    for (int i = 0; i < n; i++) {
        int r = board[i].value - 2;        // 0-12  (value 2=0, A=12)
        int s = (int)board[i].suit;        // 0-3
        if (r >= 0 && r < 13) rank_count[r]++;
        if (s >= 0 && s <  4) suit_count[s]++;
        ranks[i] = r;
    }

    // flush_draw: max suited count normalised to [0,1]
    int max_suit = *std::max_element(suit_count, suit_count + 4);
    float flush_draw     = (n > 0) ? std::max(0, max_suit - 1) / 4.0f : 0.0f;

    // two_flush: board has 3+ of one suit (made flush possible)
    float two_flush      = (max_suit >= 3) ? 1.0f : 0.0f;

    // straight_draw: any 3-card window spans 4 or fewer ranks
    float straight_draw  = 0.0f;
    if (n >= 3) {
        int sr[5];
        for (int i = 0; i < n; i++) sr[i] = ranks[i];
        std::sort(sr, sr + n);
        for (int i = 0; i + 2 < n; i++)
            if (sr[i + 2] - sr[i] <= 4) { straight_draw = 1.0f; break; }
    }

    // paired: any rank appears >= 2 times on board
    int max_rank = *std::max_element(rank_count, rank_count + 13);
    float paired         = (max_rank >= 2) ? 1.0f : 0.0f;

    // high_card_ratio: T+ cards (rank index >= 8) / n
    int high_count = 0;
    for (int i = 0; i < n; i++) if (ranks[i] >= 8) high_count++;
    float high_card_ratio = (n > 0) ? (float)high_count / (float)n : 0.0f;

    // num_board_cards / 5  (0 preflop, 0.6 flop, 0.8 turn, 1.0 river)
    float num_norm       = (float)n / 5.0f;

    // board_wetness: blend of flush + straight draw signals
    float board_wetness  = std::min(1.0f, flush_draw * 0.5f + straight_draw * 0.5f);

    // suitedness_score: unique suits present normalised by n
    int unique_suits = 0;
    for (int s = 0; s < 4; s++) if (suit_count[s] > 0) unique_suits++;
    float suitedness_score = (n > 0) ? (float)unique_suits / (float)n : 0.0f;

    float feats[8] = {
        flush_draw, two_flush, straight_draw, paired,
        high_card_ratio, num_norm, board_wetness, suitedness_score
    };
    return torch::from_blob(feats, {1, 8}, torch::kFloat).clone();
} // end of boardToFeatures

Action TensorConverter::vectorToAction(const Info& info, float x, float y)
{
  float angle = std::atan2(y, x);
  float magnitude = std::sqrt(x*x + y*y);

  // fold zone
  if (angle > pi/3 && angle < 2*pi/3)
  {
    return info.getCheckFoldAction();
  }
  
  // call zone
  if (std::abs(angle) > 2*pi/3)
  {
    return info.getCallAction();
  }

  // raise zone logic
  // map strength to a raise size, capped at 3x pot.
  // Without this cap, accumulated rebuy stacks cause all-in bets of 600k+
  // on 10-chip pots, which wipes out all prior training progress in one hand.
  double strength = 1.0 / (1.0 + std::exp(-magnitude)); 
  
  int min_r  = info.getMinChipsToRaise();
  int pot_3x = std::max(min_r * 4, info.getPot() * 3);  // floor at 4x min-raise
  int max_r  = std::min(info.getStack(), pot_3x);

  if (min_r > max_r) return info.getAllInAction();

  int amount = min_r + (int)((max_r - min_r) * strength);
  return info.amountToAction(amount);
} // end of vectortoaction
