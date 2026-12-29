// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "InferenceBackend.h"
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
    bool isEnabled() const noexcept { return enabled_.load(); }
    State state() const noexcept { return state_.load(); }
    void setControls(Controls controls);
    Controls controls() const;
    std::string statusDetail() const;
    void setGain(float gain) noexcept;
    // Applied on the next prime/re-prime, not in the middle of buffered playback.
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
    float rawPeak() const noexcept { return rawPeak_.load(); }
    float bufferedMs() const noexcept { return bufferedMs_.load(); }

private:
    void run(std::stop_token);
    void setDetail(std::string);

    std::unique_ptr<InferenceBackend> backend_;
    magentart::core::RingBuffer input_, output_;
    magentart::core::MidiNoteTracker notes_;
    std::jthread thread_;
    std::atomic<State> state_{State::stopped};
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> session_{0};
    std::atomic<uint64_t> underruns_{0}, dropped_{0};
    std::atomic<uint64_t> processed_{0}, late_{0}, clipped_{0};
    std::atomic<float> frameMs_{0}, maxFrameMs_{0}, rawPeak_{0}, bufferedMs_{0};
    std::atomic<float> gain_{0.7f};
    std::atomic<int> prebufferFrames_{2};
    mutable std::mutex controlsMutex_, detailMutex_;
    Controls controls_;
    std::string detail_;
    // Audio callback-only state.
    float smoothedGain_ = 0.0f;
    bool primed_ = false;
    uint64_t audioSession_ = 0;
};
}
