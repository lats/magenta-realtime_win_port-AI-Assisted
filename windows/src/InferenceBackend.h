// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <stop_token>
#include <string>

namespace mrtwin {
inline constexpr int sampleRate = 48000;
inline constexpr int frameSamples = 1920;
inline constexpr int frameValues = frameSamples * 2;
using AudioFrame = std::array<float, frameValues>;
using Notes = std::array<int, 128>;

struct Controls {
    std::string prompt;
    float temperature = 1.0f;
    int topK = 40;
    bool midi = false;
    float mrt3AudioCfg = 1.2f;
    int mrt3Role = -1; // -1 = unconditioned, otherwise upstream ROLE_NAMES index
    bool mrt3Gate = true;
    float mrt3GateDb = -60.f; // shared gate threshold; historical field name
    bool mrt2InputStyle = false;
};

struct FrameRequest {
    AudioFrame audio{};
    Notes notes{};
    Controls controls;
};

// A request epoch changes on disconnect/reconnect, independently of host shutdown.
// Only read atomics; never call socket operations from the audio/UI thread.
struct SessionStop {
    std::stop_token lifetime;
    const std::atomic<uint64_t>* intent = nullptr;
    uint64_t expected = 0;
    bool stop_requested() const noexcept {
        return lifetime.stop_requested() || (intent && intent->load() != expected);
    }
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    // All calls occur on the inference thread, never the host callback.
    virtual void connect(SessionStop stop) = 0;
    virtual void process(const FrameRequest&, AudioFrame&, SessionStop stop) = 0;
    virtual std::string description() const = 0;
    virtual void disconnect() noexcept = 0;
};
}
