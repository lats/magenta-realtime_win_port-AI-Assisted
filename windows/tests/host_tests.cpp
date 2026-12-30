// SPDX-License-Identifier: Apache-2.0
#include <juce_audio_utils/juce_audio_utils.h>
#include "../src/WorkerProcess.h"
#include "../src/SocketBackend.h"
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed: " #expr << " line " << __LINE__ << '\n'; std::exit(1); } } while (false)

juce::RangedAudioParameter* parameter(juce::AudioProcessor& processor, const juce::String& id) {
    for (auto* param : processor.getParameters())
        if (auto* ranged = dynamic_cast<juce::RangedAudioParameter*>(param))
            if (ranged->getParameterID() == id) return ranged;
    return nullptr;
}

void testManagedWorker() {
    using namespace mrtwin;
    using namespace std::chrono_literals;
    // Explicit CI opt-in only: local build/test must never start a model worker.
    if (juce::SystemStats::getEnvironmentVariable("MRT_TEST_MANAGED_WORKER", "") != "1") return;
    WorkerProcess worker;
    worker.start(WorkerProcess::echo);
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (worker.state() == WorkerProcess::State::starting && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(50ms);
        worker.poll();
    }
    if (worker.state() != WorkerProcess::State::ready)
        std::cerr << worker.status().toStdString() << " log: " << worker.logPath().toStdString() << '\n';
    CHECK(worker.state() == WorkerProcess::State::ready);
    CHECK(worker.port() > 0);
    WorkerProcess second;
    second.start(WorkerProcess::echo);
    CHECK(second.state() == WorkerProcess::State::failed); // managed-worker lease
    std::atomic<int> port{worker.port()};
    SocketBackend socket(port);
    SessionStop stop{};
    socket.connect(stop);
    FrameRequest req;
    req.audio.fill(0.125f);
    AudioFrame out{};
    socket.process(req, out, stop);
    CHECK(out == req.audio);
    socket.disconnect();
    worker.stop();
    CHECK(!worker.running());
    bool refused = false;
    try { socket.connect(stop); } catch (const std::exception&) { refused = true; }
    socket.disconnect();
    CHECK(refused);
    std::cout << "Managed echo process/job/lease test passed\n";
}

int main() {
    // Initialise JUCE's message infrastructure only; do not open an audio device,
    // create a plugin window or start a worker.
    juce::ScopedJuceInitialiser_GUI init;
    std::unique_ptr<juce::AudioProcessor> processor(createPluginFilter());
    CHECK(processor != nullptr);
    CHECK(processor->getParameters().size() == 9);
    processor->setRateAndBufferSizeDetails(48000, 512);
    processor->prepareToPlay(48000, 512);
    CHECK(processor->getLatencySamples() == 5760);
    processor->releaseResources();

    processor->setRateAndBufferSizeDetails(44100, 256);
    processor->prepareToPlay(44100, 256);
    CHECK(processor->getLatencySamples() > 5292); // 120ms + SRC delay
    auto* gain = parameter(*processor, "gain");
    auto* temperature = parameter(*processor, "temperature");
    auto* topK = parameter(*processor, "topK");
    auto* midi = parameter(*processor, "midi");
    auto* cfg = parameter(*processor, "mrt3AudioCfg");
    auto* role = parameter(*processor, "mrt3Role");
    auto* gate = parameter(*processor, "mrt3Gate");
    auto* gateDb = parameter(*processor, "mrt3GateDb");
    auto* inputStyle = parameter(*processor, "mrt2InputStyle");
    CHECK(gain && temperature && topK && midi && cfg && role && gate && gateDb && inputStyle);
    CHECK(inputStyle->getValue() == 0.f);
    inputStyle->setValueNotifyingHost(1.f);
    CHECK(std::abs(cfg->convertFrom0to1(cfg->getValue()) - 1.2f) < 0.001f);
    CHECK(gate->getValue() == 1.f);
    cfg->setValueNotifyingHost(cfg->convertTo0to1(1.7f));
    role->setValueNotifyingHost(role->convertTo0to1(3.f));
    gate->setValueNotifyingHost(0.f);
    gateDb->setValueNotifyingHost(gateDb->convertTo0to1(-50.f));
    gain->setValueNotifyingHost(gain->convertTo0to1(0.25f));
    temperature->setValueNotifyingHost(temperature->convertTo0to1(1.5f));
    topK->setValueNotifyingHost(topK->convertTo0to1(17.f));
    midi->setValueNotifyingHost(1.f);
    juce::MemoryBlock state;
    processor->getStateInformation(state);
    CHECK(state.getSize() > 0);
    gain->setValueNotifyingHost(1.f);
    temperature->setValueNotifyingHost(0.f);
    topK->setValueNotifyingHost(1.f);
    midi->setValueNotifyingHost(0.f);
    cfg->setValueNotifyingHost(0.f);
    role->setValueNotifyingHost(0.f);
    gate->setValueNotifyingHost(1.f);
    gateDb->setValueNotifyingHost(0.f);
    inputStyle->setValueNotifyingHost(0.f);
    processor->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    CHECK(std::abs(gain->convertFrom0to1(gain->getValue()) - 0.25f) < 0.001f);
    CHECK(std::abs(temperature->convertFrom0to1(temperature->getValue()) - 1.5f) < 0.001f);
    CHECK(std::abs(topK->convertFrom0to1(topK->getValue()) - 17.f) < 0.001f);
    CHECK(midi->getValue() == 1.f);
    CHECK(std::abs(cfg->convertFrom0to1(cfg->getValue()) - 1.7f) < 0.001f);
    CHECK(std::abs(role->convertFrom0to1(role->getValue()) - 3.f) < 0.001f);
    CHECK(gate->getValue() == 0.f);
    CHECK(inputStyle->getValue() == 1.f);
    CHECK(std::abs(gateDb->convertFrom0to1(gateDb->getValue()) + 50.f) < 0.001f);
    // Legacy states are still loadable; missing MRT3 fields get safe defaults.
    juce::ValueTree legacy("MRTWindowsState");
    juce::MemoryBlock oldState;
    juce::MemoryOutputStream stream(oldState, false);
    legacy.writeToStream(stream);
    processor->setStateInformation(oldState.getData(), static_cast<int>(oldState.getSize()));
    CHECK(inputStyle->getValue() == 0.f);
    CHECK(std::abs(cfg->convertFrom0to1(cfg->getValue()) - 1.2f) < 0.001f);
    CHECK(gate->getValue() == 1.f);

    juce::AudioBuffer<float> audio(2, 257);
    juce::MidiBuffer events;
    for (const bool offline : {false, true}) {
        processor->setNonRealtime(offline);
        audio.clear();
        audio.setSample(0, 0, 0.5f);
        audio.setSample(1, 100, 0.5f);
        events.addEvent(juce::MidiMessage::noteOn(1, 60, 0.5f), 100);
        processor->processBlock(audio, events);
        CHECK(audio.getMagnitude(0, audio.getNumSamples()) == 0.f);
        CHECK(events.isEmpty());
    }
    processor->releaseResources();
    testManagedWorker();
    std::cout << "JUCE host processor tests passed\n";
}
