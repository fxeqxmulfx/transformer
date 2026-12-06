#pragma once

namespace centi {
inline constexpr float rmsEpsilon = 1e-5f;
inline constexpr double adamEpsilon = 1e-8;

struct AttentionEpsilon {
    float qk, scores;
};

// Only the archived isolated SUMMARY architecture uses the older attention denominators.
inline constexpr AttentionEpsilon attention_epsilon(bool isolated) {
    return isolated ? AttentionEpsilon{1.f / 8388608.f, 1e-8f} : AttentionEpsilon{rmsEpsilon, rmsEpsilon};
}
} // namespace centi
