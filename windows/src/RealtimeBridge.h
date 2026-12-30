// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "InferenceBackend.h"
#include "RateConverter.h"
#include <magentart/ring_buffer.h>
#include "midi_note_tracker.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>

namespace mrtwin {
// An MLX-independent adaptation of the upstream RealtimeRunner architecture.
// Input: audio callback -> inference thread; output: inference -> callback.
class RealtimeBridge {
public:
    enum class State { stopped, unsupportedRate, idle, connecting, connected, failed };

    explicit RealtimeBridge(std::unique_ptr<InferenceBackend>);
    ~RealtimeBridge();
    // Call only during host lifecycle, with no concurrent processAudio call.
    void prepare(double hostRate);
    void shutdown();

    void setEnabled(bool enabled) noexcept;
    bool isEnabled() const noexcept { return (intent_.load() & 1u) != 0; }
    State state() const noexcept { return state_.load(); }
    void setControls(Controls controls);
    void setPrompt(std::string prompt);
    // Audio-thread-safe parameter updates, no string copying or mutex.
    void setRealtimeControls(float temperature, int topK, bool midi) noexcept;
    void setMrt3Controls(float audioCfg, int role, bool gate, float gateDb) noexcept;
    void setMrt2InputStyle(bool enabled) noexcept { mrt2InputStyle_.store(enabled); }
    Controls controls() const;
    std::string statusDetail() const;
    void setGain(float gain) noexcept;
    // Changing the requested buffer disconnects an active session.
    void setPrebufferFrames(int frames) noexcept;
    int prebufferFrames() const noexcept { return prebufferFrames_.load(); }
    void noteOn(int pitch) noexcept { notes_.noteOn(pitch); }
    void noteOff(int pitch) noexcept { notes_.noteOff(pitch); }
    void allNotesOff() noexcept;

    // Interleaved transport internally. Input pointers may alias output pointers.
    // nullptr input means silence. This function performs no allocation, locks or I/O.
    void processAudio(const float* inL, const float* inR,
                      float* outL, float* outR, int samples) noexcept;

    uint64_t underruns() const noexcept { return underruns_.load(); }
    uint64_t droppedInputSamples() const noexcept { return dropped_.load(); }
    float lastFrameMs() const noexcept { return frameMs_.load(); }
    float maxFrameMs() const noexcept { return maxFrameMs_.load(); }
    uint64_t processedFrames() const noexcept { return processed_.load(); }
    uint64_t lateFrames() const noexcept { return late_.load(); }
    uint64_t clippedSamples() const noexcept { return clipped_.load(); }
    float inputPeak() const noexcept { return inputPeak_.load(); }
    float rawPeak() const noexcept { return rawPeak_.load(); }
    float bufferedMs() const noexcept { return bufferedMs_.load(); }
    int nominalLatencySamples() const noexcept {
        return (prebufferFrames_.load() + 1) * hostFrameSamples_.load() + filterLatency_.load();
    }
    float hostSampleRate() const noexcept { return hostRate_.load(); }
    uint64_t startupLateSamples() const noexcept { return startupLate_.load(); }

private:
    void run(std::stop_token);
    void setDetail(std::string);

    std::unique_ptr<InferenceBackend> backend_;
    // Keep the original SPSC algorithm; scale capacity for two 192 kHz stereo frames.
    using HostRing = magentart::core::FixedRingBuffer<32768>;
    HostRing input_, output_;
    std::unique_ptr<RateConverter> converter_;
    std::atomic<int> hostFrameSamples_{frameSamples}, filterLatency_{0};
    std::atomic<float> hostRate_{sampleRate};
    float gainAlpha_ = 0.0020811647f;
    magentart::core::MidiNoteTracker notes_;
    std::jthread thread_;
    std::atomic<State> state_{State::stopped};
    // Low bit is connection intent; remaining bits are a monotonic request epoch.
    std::atomic<uint64_t> intent_{0}, activeIntent_{0};
    std::atomic<uint64_t> underruns_{0}, dropped_{0};
    std::atomic<uint64_t> processed_{0}, late_{0}, clipped_{0}, startupLate_{0};
    std::atomic<float> frameMs_{0}, maxFrameMs_{0}, rawPeak_{0}, bufferedMs_{0};
    std::atomic<float> inputPeak_{0};
    std::atomic<float> gain_{0.7f};
    std::atomic<int> prebufferFrames_{2};
    mutable std::mutex controlsMutex_, detailMutex_;
    std::string prompt_;
    std::atomic<float> temperature_{1.f};
    std::atomic<int> topK_{40};
    std::atomic<bool> midi_{false};
    std::atomic<float> mrt3AudioCfg_{1.2f}, mrt3GateDb_{-60.f};
    std::atomic<int> mrt3Role_{-1};
    std::atomic<bool> mrt3Gate_{true}, mrt2InputStyle_{false};
    std::string detail_;
    // Audio callback-only state.
    float smoothedGain_ = 0.0f;
    bool primed_ = false, everPrimed_ = false;
    int playoutWait_ = 0;
    uint64_t audioSession_ = 0;
};
}
