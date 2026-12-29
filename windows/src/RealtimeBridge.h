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
    std::atomic<float> frameMs_{0}, gain_{0.7f};
    mutable std::mutex controlsMutex_, detailMutex_;
    Controls controls_;
    std::string detail_;
    // Audio callback-only state.
    float smoothedGain_ = 0.0f;
    bool primed_ = false;
    uint64_t audioSession_ = 0;
};
}
