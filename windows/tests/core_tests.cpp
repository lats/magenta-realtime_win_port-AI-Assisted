// SPDX-License-Identifier: Apache-2.0
#include "RealtimeBridge.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>
#include <numbers>
using namespace mrtwin;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed: " #expr << " line " << __LINE__ << '\n'; std::exit(1); } } while (false)

class TestBackend : public InferenceBackend {
public:
    void connect(SessionStop) override { connected = true; }
    void process(const FrameRequest& req, AudioFrame& out, SessionStop) override {
        out = req.audio;
        int state = req.notes[60];
        if (state == 2) sawOnset = true;
        if (sawOnset && state == 0) sawRelease = true;
        ++frames;
    }
    std::string description() const override { return "test"; }
    void disconnect() noexcept override { connected = false; }
    std::atomic<bool> connected{false}, sawOnset{false}, sawRelease{false};
    std::atomic<int> frames{0};
};

class OverRangeBackend : public InferenceBackend {
public:
    void connect(SessionStop) override {}
    void process(const FrameRequest&, AudioFrame& out, SessionStop stop) override {
        if (++frames == 2) {
            while (!releaseSecond.load() && !stop.stop_requested()) std::this_thread::sleep_for(1ms);
        }
        for (size_t i = 0; i < out.size(); i += 2) {
            out[i] = 2.5f;
            out[i+1] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    std::string description() const override { return "over-range test"; }
    void disconnect() noexcept override {}
    std::atomic<int> frames{0};
    std::atomic<bool> releaseSecond{false};
};

template<class F> bool waitFor(F condition) {
    for (int i = 0; i < 500; ++i) {
        if (condition()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return false;
}

class CancellationBackend final : public InferenceBackend {
public:
    void connect(SessionStop) override { ++connections; }
    void process(const FrameRequest& request, AudioFrame& out, SessionStop cancel) override {
        if (connections.load() == 1) {
            started = true;
            while (!cancel.stop_requested()) std::this_thread::sleep_for(1ms);
            cancelled = true;
            throw std::runtime_error("Cancelled");
        }
        out = request.audio;
    }
    std::string description() const override { return "cancel test"; }
    void disconnect() noexcept override {}
    std::atomic<int> connections{0};
    std::atomic<bool> started{false}, cancelled{false};
};

void testCancellation() {
    auto backend = std::make_unique<CancellationBackend>();
    auto* observed = backend.get();
    auto bridge = std::make_unique<RealtimeBridge>(std::move(backend));
    bridge->prepare(48000);
    bridge->setEnabled(true);
    CHECK(waitFor([&] { return bridge->state() == RealtimeBridge::State::connected; }));
    std::array<float, frameSamples> l{}, r{};
    bridge->processAudio(nullptr, nullptr, l.data(), r.data(), frameSamples);
    CHECK(waitFor([&] { return observed->started.load(); }));
    // Re-enable before the old blocked call has completed.
    bridge->setEnabled(false);
    bridge->setEnabled(true);
    CHECK(waitFor([&] { return observed->cancelled.load() && observed->connections.load() >= 2
                             && bridge->state() == RealtimeBridge::State::connected; }));
    CHECK(bridge->isEnabled());
    bridge->setEnabled(false);
    CHECK(waitFor([&] { return bridge->state() == RealtimeBridge::State::idle; }));
    bridge->shutdown();
}

void testBackpressure() {
    auto backend = std::make_unique<CancellationBackend>();
    auto* observed = backend.get();
    auto bridge = std::make_unique<RealtimeBridge>(std::move(backend));
    bridge->prepare(48000);
    bridge->setEnabled(true);
    CHECK(waitFor([&] { return bridge->state() == RealtimeBridge::State::connected; }));
    std::array<float, frameSamples> left{}, right{};
    const auto tick = [&] {
        bridge->processAudio(nullptr, nullptr, left.data(), right.data(), frameSamples);
    };
    tick();
    CHECK(waitFor([&] { return observed->started.load(); }));
    // The first inference is deliberately blocked. Two more frames fit in
    // the input ring; the fourth total frame cannot fit and must be dropped.
    tick();
    tick();
    CHECK(bridge->droppedInputSamples() == 0);
    tick();
    CHECK(bridge->droppedInputSamples() > 0);
    CHECK(bridge->startupLateSamples() > 0);
    CHECK(bridge->processedFrames() == 0);
    bridge->shutdown();
    CHECK(observed->cancelled.load());
}

void testRateConverter(unsigned rate) {
    RateConverter converter(rate);
    const auto n = converter.hostFrames();
    std::vector<float> host(2 * n, 0.f), returned(2 * n, 0.f);
    AudioFrame model{};
    for (unsigned frame = 0; frame < 50; ++frame) {
        for (unsigned i = 0; i < n; ++i) {
            host[2*i] = 0.4f;
            host[2*i+1] = -0.2f;
        }
        converter.toModel(host.data(), model.data());
        converter.fromModel(model.data(), returned.data());
        if (frame > 1) {
            CHECK(std::abs(returned[0] - 0.4f) < 0.005f);
            CHECK(std::abs(returned[1] + 0.2f) < 0.005f);
            CHECK(std::abs(returned.back() + 0.2f) < 0.005f);
        }
        if (rate == sampleRate) CHECK(returned == host);
    }
    CHECK((converter.filterLatencySamples() == 0) == (rate == sampleRate));
    converter.reset();
    std::fill(host.begin(), host.end(), 0.f);
    converter.toModel(host.data(), model.data());
    converter.fromModel(model.data(), returned.data());
    CHECK(std::all_of(returned.begin(), returned.end(), [](float x) { return x == 0.f; }));
}

void testAliasing() {
    RateConverter converter(96000);
    std::vector<float> host(converter.hostFrames() * 2);
    AudioFrame model{};
    double sum = 0;
    // A 32 kHz test signal lies outside the model's 24 kHz Nyquist band.
    for (int frame = 0; frame < 4; ++frame) {
        for (unsigned i = 0; i < converter.hostFrames(); ++i)
            host[2*i] = host[2*i+1] = static_cast<float>(
                std::sin(2 * std::numbers::pi * 32000 * i / 96000.0));
        converter.toModel(host.data(), model.data());
    }
    for (float v : model) sum += v * v;
    CHECK(std::sqrt(sum / model.size()) < 0.01);
}

void testHostRate(int rate) {
    auto source = std::make_unique<TestBackend>();
    auto bridge = std::make_unique<RealtimeBridge>(std::move(source));
    bridge->prepare(rate);
    CHECK(bridge->state() == RealtimeBridge::State::idle);
    const int n = rate / 25;
    CHECK(bridge->nominalLatencySamples() >= 3 * n);
    bridge->setGain(1);
    bridge->setEnabled(true);
    CHECK(waitFor([&] { return bridge->state() == RealtimeBridge::State::connected; }));
    std::vector<float> l(n), r(n);
    bool heard = false;
    for (int f = 0; f < 16; ++f) {
        std::fill(l.begin(), l.end(), 0.4f);
        std::fill(r.begin(), r.end(), -0.2f);
        for (int pos = 0; pos < n;) {
            const int count = std::min(n - pos, pos % 2 ? 511 : 127);
            bridge->processAudio(l.data() + pos, r.data() + pos,
                                 l.data() + pos, r.data() + pos, count);
            pos += count;
        }
        if (f < 3) CHECK(std::all_of(l.begin(), l.end(), [](float x) { return x == 0.f; }));
        if (f >= 3) heard |= l.back() > 0.3f && r.back() < -0.15f;
        // This is a functional test, not a wall-clock benchmark. Wait for the
        // actual committed output after each simulated boundary, rather than
        // depending on scheduler granularity or a fixed sleep. During the
        // third startup frame the two-frame output ring is full.
        const auto expected = static_cast<uint64_t>(f < 2 ? f + 1 : f);
        CHECK(waitFor([&] { return bridge->processedFrames() >= expected; }));
    }
    CHECK(heard);
    CHECK(bridge->droppedInputSamples() == 0);
    CHECK(bridge->underruns() == 0);
    CHECK(bridge->startupLateSamples() == 0);
    CHECK(bridge->processedFrames() >= 12);
    bridge->shutdown();
}

void testInputMeterAndControls() {
    auto bridge = std::make_unique<RealtimeBridge>(std::make_unique<TestBackend>());
    bridge->prepare(48000);
    std::array<float, 32> l{}, r{};
    l[7] = -0.5f;
    r[2] = std::numeric_limits<float>::quiet_NaN();
    bridge->processAudio(l.data(), r.data(), l.data(), r.data(), 32);
    CHECK(bridge->inputPeak() == 0.5f);
    CHECK(l[7] == 0.f); // disconnected: meter shows input, output is silent
    bridge->processAudio(nullptr, nullptr, l.data(), r.data(), 32);
    CHECK(bridge->inputPeak() < 0.5f && bridge->inputPeak() > 0.f);
    bridge->setMrt3Controls(1.7f, 3, false, -50.f);
    bridge->setMrt2InputStyle(true);
    const auto c = bridge->controls();
    CHECK(c.mrt2InputStyle);
    CHECK(c.mrt3AudioCfg == 1.7f && c.mrt3Role == 3 && !c.mrt3Gate && c.mrt3GateDb == -50.f);
    bridge->shutdown();
    CHECK(bridge->inputPeak() == 0.f);
}

int main() {
    testInputMeterAndControls();
    using namespace magentart::core;
    for (unsigned rate : {16000u, 22050u, 44100u, 48000u, 88200u, 96000u, 176400u, 192000u})
        testRateConverter(rate);
    testAliasing();
    testCancellation();
    testBackpressure();
    for (int rate : {44100, 48000, 96000, 192000}) testHostRate(rate);
    {
        RingBuffer b;
        b.set_virtual_capacity(8);
        const float a[] = {1,2,3,4,5,6};
        CHECK(b.write(a, 6));
        CHECK(!b.write(a, 3));
        float dest[8]{};
        CHECK(b.read(dest, 4));
        CHECK(dest[3] == 4);
        CHECK(b.write(a, 6));
        CHECK(b.read(dest, 8));
        CHECK(dest[0] == 5 && dest[1] == 6 && dest[7] == 6);
        CHECK(!b.read(dest, 1) && dest[0] == 0);
    }
    {
        RingBuffer b; b.set_virtual_capacity(RingBuffer::kCapacity);
        std::thread producer([&] {
            for (int i = 0; i < 100000; ++i) {
                float sample = static_cast<float>(i);
                while (!b.write(&sample, 1)) std::this_thread::yield();
            }
        });
        for (int i = 0; i < 100000; ++i) {
            while (!b.available()) std::this_thread::yield();
            float v;
            CHECK(b.read(&v, 1));
            CHECK(v == static_cast<float>(i));
        }
        producer.join();
    }
    {
        MidiNoteTracker t;
        t.noteOn(60); t.noteOff(60);
        CHECK(t.evaluateAndUpdate(60) == NOTE_ONSET_RELEASED);
        CHECK(t.evaluateAndUpdate(60) == NOTE_IDLE);
        t.noteOn(60);
        CHECK(t.evaluateAndUpdate(60) == NOTE_ONSET);
        CHECK(t.evaluateAndUpdate(60) == NOTE_SUSTAIN);
        t.noteOff(60);
        CHECK(t.evaluateAndUpdate(60) == NOTE_IDLE);
    }
    auto backend = std::make_unique<TestBackend>();
    auto* observed = backend.get();
    RealtimeBridge bridge(std::move(backend));
    bridge.prepare(44117);
    CHECK(bridge.state() == RealtimeBridge::State::unsupportedRate);
    bridge.setEnabled(true);
    CHECK(!bridge.isEnabled());
    std::array<float, frameSamples> left{}, right{};
    left.fill(0.4f);
    bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
    CHECK(left[0] == 0);
    bridge.prepare(48000);
    bridge.setControls({"test", 1.0f, 40, true});
    bridge.setGain(1);
    bridge.setEnabled(true);
    CHECK(waitFor([&] { return bridge.state() == RealtimeBridge::State::connected; }));
    bridge.noteOn(60); bridge.noteOff(60);
    left.fill(0.4f); right.fill(-0.25f);
    bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
    CHECK(waitFor([&] { return bridge.processedFrames() >= 1; }));
    CHECK(observed->sawOnset.load());
    bool heard = false;
    for (int i = 0; i < 8; ++i) {
        left.fill(0.4f); right.fill(-0.25f);
        bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
        heard = heard || (left.back() > 0.2f && right.back() < -0.1f);
        const auto expected = static_cast<uint64_t>(i == 0 ? 2 : i + 1);
        CHECK(waitFor([&] { return bridge.processedFrames() >= expected; }));
    }
    CHECK(heard);
    CHECK(observed->sawRelease.load());
    bridge.setEnabled(false);
    bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
    CHECK(left.back() == 0 && right.back() == 0);
    bridge.shutdown();
    CHECK(bridge.state() == RealtimeBridge::State::stopped);
    {
        auto source = std::make_unique<OverRangeBackend>();
        auto* observedSource = source.get();
        RealtimeBridge buffered(std::move(source));
        buffered.prepare(48000);
        CHECK(buffered.prebufferFrames() == 2);
        buffered.setPrebufferFrames(3);
        CHECK(buffered.prebufferFrames() == 2);
        buffered.setGain(0.25f);
        buffered.setEnabled(true);
        CHECK(waitFor([&] { return buffered.state() == RealtimeBridge::State::connected; }));
        std::array<float, frameSamples> l{}, r{};
        const auto tick = [&] { buffered.processAudio(nullptr, nullptr, l.data(), r.data(), frameSamples); };
        tick();
        CHECK(waitFor([&] { return buffered.processedFrames() >= 1; }));
        CHECK(buffered.rawPeak() == 2.5f);
        tick();
        CHECK(waitFor([&] { return observedSource->frames.load() >= 2; }));
        CHECK(l.back() == 0 && r.back() == 0); // first frame alone must not prime
        CHECK(buffered.bufferedMs() == 40);
        observedSource->releaseSecond = true;
        CHECK(waitFor([&] { return buffered.processedFrames() >= 2; }));
        bool audible = false;
        for (int i = 0; i < 8; ++i) {
            tick();
            audible |= l.back() > 0.59f && l.back() <= 0.6251f;
            CHECK(std::all_of(r.begin(), r.end(), [](float x) { return x == 0.0f; }));
            CHECK(waitFor([&] { return buffered.processedFrames() >= static_cast<uint64_t>(i + 2); }));
        }
        CHECK(audible);
        CHECK(buffered.clippedSamples() == 0);
        CHECK(buffered.rawPeak() == 2.5f);
        CHECK(buffered.maxFrameMs() >= 0.0f);
        buffered.setGain(1.0f);
        bool atLimit = false;
        for (int i = 0; i < 8; ++i) {
            tick();
            atLimit |= l.back() == 1.0f;
            CHECK(std::all_of(l.begin(), l.end(), [](float x) { return std::isfinite(x) && std::abs(x) <= 1.0f; }));
            CHECK(waitFor([&] { return buffered.processedFrames() >= static_cast<uint64_t>(i + 10); }));
        }
        CHECK(atLimit);
        CHECK(buffered.clippedSamples() > 0);
        buffered.setEnabled(false);
        tick();
        CHECK(l.back() == 0 && r.back() == 0);
        buffered.shutdown();
    }
    std::cout << "Portable core tests passed\n";
}
