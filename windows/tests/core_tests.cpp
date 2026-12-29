// SPDX-License-Identifier: Apache-2.0
#include "RealtimeBridge.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace mrtwin;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed: " #expr << " line " << __LINE__ << '\n'; std::exit(1); } } while (false)

class TestBackend : public InferenceBackend {
public:
    void connect(std::stop_token) override { connected = true; }
    void process(const FrameRequest& req, AudioFrame& out, std::stop_token) override {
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

template<class F> bool waitFor(F condition) {
    for (int i = 0; i < 500; ++i) {
        if (condition()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return false;
}

int main() {
    using namespace magentart::core;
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
    bridge.prepare(44100);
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
    CHECK(waitFor([&] { return observed->frames.load() >= 1; }));
    CHECK(observed->sawOnset.load());
    bool heard = false;
    for (int i = 0; i < 8; ++i) {
        left.fill(0.4f); right.fill(-0.25f);
        bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
        heard = heard || (left.back() > 0.2f && right.back() < -0.1f);
        std::this_thread::sleep_for(10ms);
    }
    CHECK(heard);
    CHECK(observed->sawRelease.load());
    bridge.setEnabled(false);
    bridge.processAudio(left.data(), right.data(), left.data(), right.data(), frameSamples);
    CHECK(left.back() == 0 && right.back() == 0);
    bridge.shutdown();
    CHECK(bridge.state() == RealtimeBridge::State::stopped);
    std::cout << "Portable core tests passed\n";
}
