// SPDX-License-Identifier: Apache-2.0
#include "RealtimeBridge.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mrtwin {
using namespace std::chrono_literals;
using magentart::core::RingBuffer;

RealtimeBridge::RealtimeBridge(std::unique_ptr<InferenceBackend> backend)
    : backend_(std::move(backend)) {
    if (!backend_) throw std::invalid_argument("Inference backend is required");
    input_.set_virtual_capacity(RingBuffer::kCapacity);
    output_.set_virtual_capacity(RingBuffer::kCapacity);
}
RealtimeBridge::~RealtimeBridge() { shutdown(); }

void RealtimeBridge::prepare(double hostRate) {
    shutdown();
    input_.reset();
    output_.reset();
    allNotesOff();
    for (int i = 0; i < 128; ++i) notes_.evaluateAndUpdate(i);
    primed_ = false;
    audioSession_ = session_.load();
    smoothedGain_ = 0;
    underruns_ = 0;
    dropped_ = 0;
    frameMs_ = 0;
    maxFrameMs_ = 0;
    rawPeak_ = 0;
    bufferedMs_ = 0;
    processed_ = 0;
    late_ = 0;
    clipped_ = 0;
    if (std::abs(hostRate - sampleRate) > 0.5) {
        setDetail("Set the DAW or audio device to 48 kHz for this development build.");
        state_ = State::unsupportedRate;
        return;
    }
    setDetail("Start the local worker, then connect.");
    state_ = State::idle;
    thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
}
void RealtimeBridge::shutdown() {
    enabled_ = false;
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
    state_ = State::stopped;
}
void RealtimeBridge::setEnabled(bool enabled) noexcept {
    const auto s = state_.load();
    enabled_.store(enabled && s != State::stopped && s != State::unsupportedRate);
}
void RealtimeBridge::allNotesOff() noexcept {
    for (int i = 0; i < 128; ++i) notes_.noteOff(i);
}
void RealtimeBridge::setControls(Controls c) {
    c.prompt.resize(std::min(c.prompt.size(), size_t{4096}));
    c.temperature = std::isfinite(c.temperature) ? std::clamp(c.temperature, 0.0f, 3.0f) : 1.0f;
    c.topK = std::clamp(c.topK, 1, 1024);
    std::lock_guard lock(controlsMutex_);
    controls_ = std::move(c);
}
Controls RealtimeBridge::controls() const {
    std::lock_guard lock(controlsMutex_);
    return controls_;
}
void RealtimeBridge::setDetail(std::string s) {
    std::lock_guard lock(detailMutex_);
    detail_ = std::move(s);
}
std::string RealtimeBridge::statusDetail() const {
    std::lock_guard lock(detailMutex_);
    return detail_;
}
void RealtimeBridge::setGain(float gain) noexcept {
    gain_.store(std::isfinite(gain) ? std::clamp(gain, 0.0f, 1.0f) : 0.0f);
}

void RealtimeBridge::setPrebufferFrames(int frames) noexcept {
    prebufferFrames_.store(std::clamp(frames, 1, 2));
}

void RealtimeBridge::processAudio(const float* inL, const float* inR,
                                 float* outL, float* outR, int samples) noexcept {
    constexpr int chunkSize = 512;
    std::array<float, chunkSize * 2> in{}, out{};
    // 10 ms one-pole gain smoothing, as in the original runner.
    constexpr float alpha = 0.0020811647f;
    for (int pos = 0; pos < samples; ) {
        const int n = std::min(chunkSize, samples - pos);
        const auto count = static_cast<size_t>(2 * n);
        const bool connected = enabled_.load() && state_.load() == State::connected;
        if (connected) {
            const auto currentSession = session_.load();
            if (audioSession_ != currentSession) {
                output_.drain();
                primed_ = false;
                audioSession_ = currentSession;
            }
            for (int i = 0; i < n; ++i) {
                in[2*i] = inL ? inL[pos+i] : 0.f;
                in[2*i+1] = inR ? inR[pos+i] : in[2*i];
            }
            // Full writes only; never block the DAW on a slow GPU.
            if (!input_.write(in.data(), count)) dropped_.fetch_add(n);
            // Two frames fit in the original ring (7680 of 8192 float values).
            static_assert(2 * frameValues <= RingBuffer::kCapacity);
            if (!primed_ && output_.available() >=
                            static_cast<size_t>(prebufferFrames_.load()) * frameValues) {
                primed_ = true;
                smoothedGain_ = 0.0f; // fade in when starting/recovering
            }
            if (primed_) {
                if (!output_.read(out.data(), count)) {
                    underruns_.fetch_add(1);
                    primed_ = false;
                }
            } else {
                std::fill_n(out.data(), count, 0.0f);
            }
        } else {
            output_.drain();
            primed_ = false;
            std::fill_n(out.data(), count, 0.0f);
        }
        // Only the output consumer may read available(); publish a snapshot for the UI.
        bufferedMs_.store(static_cast<float>(output_.available()) * 500.0f / sampleRate,
                          std::memory_order_relaxed);
        const float target = gain_.load(std::memory_order_relaxed);
        uint64_t clipped = 0;
        for (int i = 0; i < n; ++i) {
            smoothedGain_ += alpha * (target - smoothedGain_);
            const auto l = out[2*i] * smoothedGain_;
            const auto r = out[2*i+1] * smoothedGain_;
            clipped += static_cast<uint64_t>(std::abs(l) > 1.0f);
            clipped += static_cast<uint64_t>(std::abs(r) > 1.0f);
            outL[pos+i] = std::clamp(l, -1.0f, 1.0f);
            outR[pos+i] = std::clamp(r, -1.0f, 1.0f);
        }
        if (clipped) clipped_.fetch_add(clipped, std::memory_order_relaxed);
        pos += n;
    }
}

void RealtimeBridge::run(std::stop_token stop) {
    FrameRequest request;
    AudioFrame output{};
    bool open = false;
    while (!stop.stop_requested()) {
        if (!enabled_.load()) {
            if (open) {
                backend_->disconnect();
                open = false;
                state_ = State::idle;
                setDetail("Disconnected.");
            }
            input_.drain(); // consumer-only, safe with the audio producer
            std::this_thread::sleep_for(2ms);
            continue;
        }
        try {
            if (!open) {
                state_ = State::connecting;
                input_.drain();
                setDetail("Connecting to local worker...");
                backend_->connect(stop);
                open = true;
                session_.fetch_add(1);
                state_ = State::connected;
                setDetail("Connected; waiting for processed audio.");
            }
            if (input_.available() < frameValues || output_.free_space() < frameValues) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            if (!input_.read(request.audio.data(), frameValues)) continue;
            request.controls = controls();
            // Preserve the original onset latch, advancing each pitch exactly once
            // for every inference frame. -1 masks, 0 off, 1 sustain, 2 onset.
            for (int pitch = 0; pitch < 128; ++pitch) {
                using namespace magentart::core;
                const auto s = notes_.evaluateAndUpdate(pitch);
                request.notes[pitch] = !request.controls.midi ? -1 :
                    s == NOTE_IDLE ? 0 : s == NOTE_SUSTAIN ? 1 : 2;
            }
            const auto start = std::chrono::steady_clock::now();
            backend_->process(request, output, stop);
            const float elapsed = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            maxFrameMs_.store(std::max(maxFrameMs_.load(), elapsed));
            frameMs_ = elapsed;
            if (elapsed > 40.0f) late_.fetch_add(1);
            processed_.fetch_add(1);
            setDetail(backend_->description());
            if (enabled_.load() && !stop.stop_requested()) {
                float peak = 0.0f;
                for (auto& value : output) {
                    if (!std::isfinite(value)) value = 0.0f;
                    peak = std::max(peak, std::abs(value));
                }
                rawPeak_ = peak; // preserve over-range floats until AFTER volume gain
                output_.write(output.data(), frameValues);
            }
        } catch (const std::exception& e) {
            backend_->disconnect();
            open = false;
            enabled_ = false;
            if (!stop.stop_requested()) {
                setDetail(e.what());
                state_ = State::failed;
            }
        }
    }
    backend_->disconnect();
}
}
