// SPDX-License-Identifier: Apache-2.0
#include "RealtimeBridge.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrtwin {
using namespace std::chrono_literals;


RealtimeBridge::RealtimeBridge(std::unique_ptr<InferenceBackend> backend)
    : backend_(std::move(backend)) {
    if (!backend_) throw std::invalid_argument("Inference backend is required");

}
RealtimeBridge::~RealtimeBridge() { shutdown(); }

void RealtimeBridge::prepare(double hostRate) {
    shutdown();
    input_.reset();
    output_.reset();
    allNotesOff();
    for (int i = 0; i < 128; ++i) notes_.evaluateAndUpdate(i);
    primed_ = false;
    everPrimed_ = false;
    playoutWait_ = 0;
    audioSession_ = 0;
    smoothedGain_ = 0;
    underruns_ = 0;
    dropped_ = 0;
    frameMs_ = 0;
    maxFrameMs_ = 0;
    rawPeak_ = 0;
    inputPeak_ = 0;
    bufferedMs_ = 0;
    processed_ = 0;
    late_ = 0;
    clipped_ = 0;
    startupLate_ = 0;
    converter_.reset();
    hostRate_ = 0.f;
    hostFrameSamples_ = 0;
    filterLatency_ = 0;
    if (!RateConverter::supports(hostRate)) {
        setDetail("Unsupported audio rate (use 44.1, 48, 88.2, 96, 176.4 or 192 kHz).");
        state_ = State::unsupportedRate;
        return;
    }
    try {
        converter_ = std::make_unique<RateConverter>(static_cast<unsigned>(std::round(hostRate)));
    } catch (const std::exception& e) {
        setDetail(e.what());
        state_ = State::unsupportedRate;
        return;
    }
    hostRate_ = static_cast<float>(hostRate);
    hostFrameSamples_ = static_cast<int>(converter_->hostFrames());
    filterLatency_ = static_cast<int>(converter_->filterLatencySamples());
    gainAlpha_ = static_cast<float>(1.0 - std::exp(-1.0 / (0.01 * hostRate)));
    // Preserve the same ~85.33 ms stereo ring capacity at every rate.
    const auto capacity = static_cast<size_t>(std::ceil(hostRate * 8192.0 / sampleRate / 2.0)) * 2;
    input_.set_virtual_capacity(capacity);
    output_.set_virtual_capacity(capacity);
    setDetail("Start the local worker, then connect.");
    state_ = State::idle;
    thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
}
void RealtimeBridge::shutdown() {
    setEnabled(false);
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
    inputPeak_ = 0;
    state_ = State::stopped;
}
void RealtimeBridge::setEnabled(bool enabled) noexcept {
    const auto s = state_.load();
    const uint64_t desired = enabled && s != State::stopped && s != State::unsupportedRate ? 1u : 0u;
    auto previous = intent_.load();
    while ((previous & 1u) != desired) {
        const auto next = ((previous + 2u) & ~uint64_t{1}) | desired;
        if (intent_.compare_exchange_weak(previous, next)) break;
    }
}
void RealtimeBridge::allNotesOff() noexcept {
    for (int i = 0; i < 128; ++i) notes_.noteOff(i);
}
void RealtimeBridge::setControls(Controls c) {
    setPrompt(std::move(c.prompt));
    setRealtimeControls(c.temperature, c.topK, c.midi);
    setMrt3Controls(c.mrt3AudioCfg, c.mrt3Role, c.mrt3Gate, c.mrt3GateDb);
    setMrt2InputStyle(c.mrt2InputStyle);
}
void RealtimeBridge::setPrompt(std::string prompt) {
    prompt.resize(std::min(prompt.size(), size_t{4096}));
    std::lock_guard lock(controlsMutex_);
    prompt_ = std::move(prompt);
}
void RealtimeBridge::setRealtimeControls(float temperature, int topK, bool midi) noexcept {
    temperature_.store(std::isfinite(temperature) ? std::clamp(temperature, 0.f, 3.f) : 1.f);
    topK_.store(std::clamp(topK, 1, 1024));
    midi_.store(midi);
}
void RealtimeBridge::setMrt3Controls(float audioCfg, int role, bool gate, float gateDb) noexcept {
    mrt3AudioCfg_.store(std::isfinite(audioCfg) ? std::clamp(audioCfg, 0.f, 2.f) : 1.2f);
    mrt3Role_.store(std::clamp(role, -1, 6));
    mrt3Gate_.store(gate);
    mrt3GateDb_.store(std::isfinite(gateDb) ? std::clamp(gateDb, -90.f, -30.f) : -60.f);
}
Controls RealtimeBridge::controls() const {
    std::lock_guard lock(controlsMutex_);
    return {prompt_, temperature_.load(), topK_.load(), midi_.load(),
            mrt3AudioCfg_.load(), mrt3Role_.load(), mrt3Gate_.load(), mrt3GateDb_.load(),
            mrt2InputStyle_.load()};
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
    const int requested = std::clamp(frames, 1, 2);
    if (prebufferFrames_.exchange(requested) != requested) setEnabled(false);
}

void RealtimeBridge::processAudio(const float* inL, const float* inR,
                                 float* outL, float* outR, int samples) noexcept {
    // Measure incoming audio before writing in-place output, even when disconnected.
    float peak = 0.f;
    for (int i = 0; i < samples; ++i) {
        if (inL && std::isfinite(inL[i])) peak = std::max(peak, std::abs(inL[i]));
        if (inR && std::isfinite(inR[i])) peak = std::max(peak, std::abs(inR[i]));
    }
    const float rate = hostRate_.load(std::memory_order_relaxed);
    const float decay = rate > 0 ? std::exp(-samples / (0.35f * rate)) : 0.f;
    inputPeak_.store(std::max(peak, inputPeak_.load(std::memory_order_relaxed) * decay),
                     std::memory_order_relaxed);
    constexpr int chunkSize = 512;
    std::array<float, chunkSize * 2> in{}, out{};
    const float alpha = gainAlpha_;
    const int hostFrames = hostFrameSamples_.load();
    const auto hostValues = static_cast<size_t>(2 * hostFrames);
    for (int pos = 0; pos < samples; ) {
        int n = std::min(chunkSize, samples - pos);
        const auto currentSession = activeIntent_.load();
        const auto requested = intent_.load();
        const bool connected = (requested & 1u) && requested == currentSession
                               && state_.load() == State::connected;
        if (connected) {
            if (audioSession_ != currentSession) {
                output_.drain();
                primed_ = false;
                everPrimed_ = false;
                startupLate_ = 0;
                playoutWait_ = (prebufferFrames_.load() + 1) * hostFrames;
                audioSession_ = currentSession;
            }
            // Split a callback at the nominal playout boundary so steady-state
            // start latency does not depend on the host's block size.
            if (playoutWait_ > 0) n = std::min(n, playoutWait_);
            const auto count = static_cast<size_t>(2 * n);
            for (int i = 0; i < n; ++i) {
                in[2*i] = inL ? inL[pos+i] : 0.f;
                in[2*i+1] = inR ? inR[pos+i] : in[2*i];
                if (!std::isfinite(in[2*i])) in[2*i] = 0.f;
                if (!std::isfinite(in[2*i+1])) in[2*i+1] = 0.f;
            }
            // Full writes only; never block the DAW on a slow GPU.
            if (!input_.write(in.data(), count)) dropped_.fetch_add(n);
            // Fixed nominal startup delay, then re-prime on actual underrun.
            const bool waiting = playoutWait_ > 0;
            if (waiting) playoutWait_ -= n;
            if (!waiting && !primed_ && output_.available() >=
                            static_cast<size_t>(prebufferFrames_.load()) * hostValues) {
                primed_ = true;
                everPrimed_ = true;
                smoothedGain_ = 0.0f; // fade in when starting/recovering
            }
            if (primed_) {
                if (!output_.read(out.data(), count)) {
                    underruns_.fetch_add(1);
                    primed_ = false;
                }
            } else {
                if (!waiting && !everPrimed_) startupLate_.fetch_add(n);
                std::fill_n(out.data(), count, 0.0f);
            }
        } else {
            output_.drain();
            primed_ = false;
            std::fill_n(out.data(), static_cast<size_t>(2 * n), 0.0f);
        }
        // Only the output consumer may read available(); publish a snapshot for the UI.
        bufferedMs_.store(hostFrames > 0 ? static_cast<float>(output_.available()) * 500.0f / hostRate_.load() : 0.0f,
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
    const size_t hostValues = 2ull * converter_->hostFrames();
    // Inference-thread buffers only (one 40 ms host stereo frame each).
    std::vector<float> hostInput(hostValues), hostOutput(hostValues);
    bool open = false;
    uint64_t openIntent = 0;
    while (!stop.stop_requested()) {
        const auto requested = intent_.load();
        if (!(requested & 1u) || (open && requested != openIntent)) {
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
        const SessionStop cancel{stop, &intent_, requested};
        try {
            if (!open) {
                state_ = State::connecting;
                input_.drain();
                setDetail("Connecting to local worker...");
                converter_->reset();
                backend_->connect(cancel);
                if (cancel.stop_requested()) throw std::runtime_error("Connection cancelled.");
                open = true;
                openIntent = requested;
                // Flush queued samples from the previous connection before publishing.
                input_.drain();
                activeIntent_ = requested;
                state_ = State::connected;
                setDetail("Connected; waiting for processed audio.");
            }
            if (input_.available() < hostValues || output_.free_space() < hostValues) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            if (!input_.read(hostInput.data(), hostValues)) continue;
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
            converter_->toModel(hostInput.data(), request.audio.data());
            backend_->process(request, output, cancel);
            // Keep non-finite model samples out of the persistent SRC history.
            for (auto& value : output) if (!std::isfinite(value)) value = 0.f;
            converter_->fromModel(output.data(), hostOutput.data());
            const float elapsed = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            maxFrameMs_.store(std::max(maxFrameMs_.load(), elapsed));
            frameMs_ = elapsed;
            if (elapsed > 40.0f) late_.fetch_add(1);
            setDetail(backend_->description());
            if (!cancel.stop_requested()) {
                float peak = 0.0f;
                for (auto& value : hostOutput) {
                    if (!std::isfinite(value)) value = 0.0f;
                    peak = std::max(peak, std::abs(value));
                }
                rawPeak_ = peak; // preserve over-range floats until AFTER volume gain
                output_.write(hostOutput.data(), hostValues);
            }
            // Publish completion after output is queued, not before. With a
            // live session, a reader observing this count can rely on the frame
            // having been committed to the output ring.
            processed_.fetch_add(1);
        } catch (const std::exception& e) {
            backend_->disconnect();
            open = false;
            if (cancel.stop_requested()) {
                if (!stop.stop_requested()) {
                    state_ = State::idle;
                    setDetail("Disconnected.");
                }
            } else {
                auto expected = requested;
                // Do not erase a newer explicit reconnect command.
                if (intent_.compare_exchange_strong(expected, (requested + 2u) & ~uint64_t{1})) {
                    setDetail(e.what());
                    state_ = State::failed;
                }
            }
        }
    }
    backend_->disconnect();
}
}
