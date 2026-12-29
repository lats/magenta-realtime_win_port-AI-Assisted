// SPDX-License-Identifier: Apache-2.0
#include <juce_audio_utils/juce_audio_utils.h>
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

int main() {
    // Initialise JUCE's message infrastructure only; do not open an audio device,
    // create a plugin window or start a worker.
    juce::ScopedJuceInitialiser_GUI init;
    std::unique_ptr<juce::AudioProcessor> processor(createPluginFilter());
    CHECK(processor != nullptr);
    CHECK(processor->getParameters().size() == 4);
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
    CHECK(gain && temperature && topK && midi);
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
    processor->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    CHECK(std::abs(gain->convertFrom0to1(gain->getValue()) - 0.25f) < 0.001f);
    CHECK(std::abs(temperature->convertFrom0to1(temperature->getValue()) - 1.5f) < 0.001f);
    CHECK(std::abs(topK->convertFrom0to1(topK->getValue()) - 17.f) < 0.001f);
    CHECK(midi->getValue() == 1.f);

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
    std::cout << "JUCE host processor tests passed\n";
}
