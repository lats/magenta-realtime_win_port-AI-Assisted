// SPDX-License-Identifier: Apache-2.0
#include <juce_audio_utils/juce_audio_utils.h>
#include "RealtimeBridge.h"
#include "SocketBackend.h"
#include <atomic>

namespace mrtwin {
class Editor;

class Processor final : public juce::AudioProcessor {
public:
    Processor() : AudioProcessor(BusesProperties()
        .withInput("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
        bridge(std::make_unique<SocketBackend>()) {}

    const juce::String getName() const override { return "Magenta RealTime Windows"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        const auto in = l.getMainInputChannelSet();
        return l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && (in == juce::AudioChannelSet::stereo() || in == juce::AudioChannelSet::mono()
                || in.isDisabled());
    }
    void prepareToPlay(double sr, int) override { bridge.prepare(sr); }
    void releaseResources() override { bridge.shutdown(); }
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals noDenormals;
        for (const auto metadata : midi) {
            if (metadata.numBytes > 3) continue; // Ignore SysEx without allocating a MidiMessage.
            const auto message = metadata.getMessage();
            if (message.isNoteOn()) bridge.noteOn(message.getNoteNumber());
            else if (message.isNoteOff()) bridge.noteOff(message.getNoteNumber());
            else if (message.isAllNotesOff() || message.isAllSoundOff()) bridge.allNotesOff();
        }
        midi.clear();
        if (buffer.getNumChannels() < 2) { buffer.clear(); return; }
        const int inputs = getTotalNumInputChannels();
        const auto* left = inputs > 0 ? buffer.getReadPointer(0) : nullptr;
        const auto* right = inputs > 1 ? buffer.getReadPointer(1) : nullptr;
        bridge.processAudio(left, right, buffer.getWritePointer(0), buffer.getWritePointer(1),
                            buffer.getNumSamples());
    }

    void getStateInformation(juce::MemoryBlock& dest) override {
        const auto c = bridge.controls();
        juce::ValueTree tree("MRTWindowsState");
        tree.setProperty("prompt", juce::String(c.prompt), nullptr);
        tree.setProperty("temperature", c.temperature, nullptr);
        tree.setProperty("topK", c.topK, nullptr);
        tree.setProperty("midi", c.midi, nullptr);
        tree.setProperty("gain", volume.load(), nullptr);
        tree.setProperty("prebufferFrames", bridge.prebufferFrames(), nullptr);
        juce::MemoryOutputStream stream(dest, false);
        tree.writeToStream(stream);
    }
    void setStateInformation(const void* data, int bytes) override {
        if (!data || bytes <= 0) return;
        const auto tree = juce::ValueTree::readFromData(data, static_cast<size_t>(bytes));
        if (!tree.hasType("MRTWindowsState")) return;
        Controls c;
        c.prompt = tree.getProperty("prompt", "").toString().toStdString();
        c.temperature = static_cast<float>(tree.getProperty("temperature", 1.0));
        c.topK = static_cast<int>(tree.getProperty("topK", 40));
        c.midi = static_cast<bool>(tree.getProperty("midi", false));
        bridge.setControls(c);
        setVolume(static_cast<float>(tree.getProperty("gain", 0.7)));
        bridge.setPrebufferFrames(static_cast<int>(tree.getProperty("prebufferFrames", 2)));
    }

    void setVolume(float v) { volume = juce::jlimit(0.0f, 1.0f, v); bridge.setGain(volume.load()); }
    RealtimeBridge bridge;
    std::atomic<float> volume{0.7f};
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit Editor(Processor& p) : AudioProcessorEditor(p), processor(p) {
        setSize(600, 432);
        title.setText("Magenta RealTime · Windows", juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(22.0f)));
        title.setColour(juce::Label::textColourId, juce::Colours::white);
        addAndMakeVisible(title);
        promptLabel.setText("Style prompt", juce::dontSendNotification);
        addAndMakeVisible(promptLabel);
        addAndMakeVisible(prompt);
        prompt.setInputRestrictions(1024);
        prompt.setTextToShowWhenEmpty("Describe an original musical style", juce::Colours::grey);
        setupSlider(temperature, temperatureLabel, "Temperature", 0.0, 3.0, 0.05);
        setupSlider(topK, topKLabel, "Top K", 1.0, 1024.0, 1.0);
        setupSlider(gain, gainLabel, "Volume", 0.0, 1.0, 0.01);
        prebufferLabel.setText("Output buffer", juce::dontSendNotification);
        prebuffer.addItem("1 frame (40 ms)", 1);
        prebuffer.addItem("2 frames (80 ms)", 2);
        prebuffer.setSelectedId(p.bridge.prebufferFrames(), juce::dontSendNotification);
        prebuffer.onChange = [this] { processor.bridge.setPrebufferFrames(prebuffer.getSelectedId()); };
        addAndMakeVisible(prebufferLabel);
        addAndMakeVisible(prebuffer);
        midi.setButtonText("MRT2 MIDI conditioning");
        addAndMakeVisible(midi);
        connect.setButtonText("Connect");
        addAndMakeVisible(connect);
        status.setJustificationType(juce::Justification::centredLeft);
        status.setMinimumHorizontalScale(0.75f);
        addAndMakeVisible(status);
        addAndMakeVisible(metrics);
        addAndMakeVisible(audioMetrics);
        addAndMakeVisible(loadMetrics);

        const auto c = p.bridge.controls();
        prompt.setText(juce::String(c.prompt), false);
        temperature.setValue(c.temperature, juce::dontSendNotification);
        topK.setValue(c.topK, juce::dontSendNotification);
        midi.setToggleState(c.midi, juce::dontSendNotification);
        gain.setValue(p.volume.load(), juce::dontSendNotification);
        prompt.onTextChange = [this] { apply(); };
        temperature.onValueChange = [this] { apply(); };
        topK.onValueChange = [this] { apply(); };
        midi.onClick = [this] { apply(); };
        gain.onValueChange = [this] { processor.setVolume(static_cast<float>(gain.getValue())); };
        connect.onClick = [this] { processor.bridge.setEnabled(!processor.bridge.isEnabled()); };
        startTimerHz(5);
        timerCallback();
    }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff1b2029)); }
    void resized() override {
        auto r = getLocalBounds().reduced(20);
        title.setBounds(r.removeFromTop(32));
        r.removeFromTop(8);
        promptLabel.setBounds(r.removeFromTop(22));
        prompt.setBounds(r.removeFromTop(30));
        r.removeFromTop(8);
        row(r, temperatureLabel, temperature);
        row(r, topKLabel, topK);
        row(r, gainLabel, gain);
        row(r, prebufferLabel, prebuffer);
        midi.setBounds(r.removeFromTop(30));
        connect.setBounds(r.removeFromTop(32).removeFromLeft(130));
        status.setBounds(r.removeFromTop(28));
        metrics.setBounds(r.removeFromTop(24));
        audioMetrics.setBounds(r.removeFromTop(24));
        loadMetrics.setBounds(r.removeFromTop(24));
    }
private:
    void setupSlider(juce::Slider& s, juce::Label& l, const char* name,
                     double min, double max, double step) {
        s.setRange(min, max, step);
        s.setSliderStyle(juce::Slider::LinearHorizontal);
        s.setTextBoxStyle(juce::Slider::TextBoxRight, false, 76, 22);
        l.setText(name, juce::dontSendNotification);
        addAndMakeVisible(l);
        addAndMakeVisible(s);
    }
    static void row(juce::Rectangle<int>& r, juce::Component& label, juce::Component& control) {
        auto line = r.removeFromTop(30);
        label.setBounds(line.removeFromLeft(124));
        control.setBounds(line);
    }
    void apply() {
        processor.bridge.setControls({prompt.getText().toStdString(),
            static_cast<float>(temperature.getValue()), static_cast<int>(topK.getValue()), midi.getToggleState()});
    }
    void timerCallback() override {
        auto& b = processor.bridge;
        connect.setButtonText(b.isEnabled() ? "Disconnect" : "Connect");
        connect.setEnabled(b.state() != RealtimeBridge::State::unsupportedRate
                           && b.state() != RealtimeBridge::State::stopped);
        status.setText(juce::String(b.statusDetail()), juce::dontSendNotification);
        prebuffer.setSelectedId(b.prebufferFrames(), juce::dontSendNotification);
        metrics.setText("Frame: " + juce::String(b.lastFrameMs(), 1) + " ms  |  Underruns: "
            + juce::String(static_cast<juce::int64>(b.underruns())) + "  |  Dropped samples: "
            + juce::String(static_cast<juce::int64>(b.droppedInputSamples())), juce::dontSendNotification);
        audioMetrics.setText("Buffered: " + juce::String(b.bufferedMs(), 1) + " ms  |  Raw peak: "
            + juce::String(b.rawPeak(), 3) + "  |  Clipped samples: "
            + juce::String(static_cast<juce::int64>(b.clippedSamples())), juce::dontSendNotification);
        loadMetrics.setText("Max frame: " + juce::String(b.maxFrameMs(), 1) + " ms  |  Late frames: "
            + juce::String(static_cast<juce::int64>(b.lateFrames())) + " / "
            + juce::String(static_cast<juce::int64>(b.processedFrames())), juce::dontSendNotification);
    }
    Processor& processor;
    juce::Label title, promptLabel, temperatureLabel, topKLabel, gainLabel, prebufferLabel, status, metrics, audioMetrics, loadMetrics;
    juce::ComboBox prebuffer;
    juce::TextEditor prompt;
    juce::Slider temperature, topK, gain;
    juce::ToggleButton midi;
    juce::TextButton connect;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new mrtwin::Processor(); }
