// SPDX-License-Identifier: Apache-2.0
#include <juce_audio_utils/juce_audio_utils.h>
#include "RealtimeBridge.h"
#include "SocketBackend.h"
#include "WorkerProcess.h"
#include "StoragePaths.h"
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace mrtwin {
class Editor;

class Processor final : public juce::AudioProcessor, private juce::AsyncUpdater, private juce::Timer {
    // SocketBackend reads the endpoint only on its inference thread.
    std::atomic<int> endpoint_{48329};
public:
    Processor() : AudioProcessor(BusesProperties()
        .withInput("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
        bridge(std::make_unique<SocketBackend>(endpoint_)),
        parameters(*this, nullptr, "MRTParameters", createParameters()) {
        temperatureParam = parameters.getRawParameterValue("temperature");
        topKParam = parameters.getRawParameterValue("topK");
        midiParam = parameters.getRawParameterValue("midi");
        gainParam = parameters.getRawParameterValue("gain");
        audioCfgParam = parameters.getRawParameterValue("mrt3AudioCfg");
        roleParam = parameters.getRawParameterValue("mrt3Role");
        gateParam = parameters.getRawParameterValue("mrt3Gate");
        gateDbParam = parameters.getRawParameterValue("mrt3GateDb");
        inputStyleParam = parameters.getRawParameterValue("mrt2InputStyle");
    }
    ~Processor() override {
        stopTimer();
        cancelPendingUpdate();
        bridge.shutdown();
        worker.stop();
    }
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameters() {
        juce::AudioProcessorValueTreeState::ParameterLayout layout;
        layout.add(std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{"temperature", 1}, "Temperature",
            juce::NormalisableRange<float>(0.f, 3.f, 0.05f), 1.f));
        layout.add(std::make_unique<juce::AudioParameterInt>(
            juce::ParameterID{"topK", 1}, "Top K", 1, 1024, 40));
        layout.add(std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{"midi", 1}, "MRT2 MIDI conditioning", false));
        layout.add(std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{"gain", 1}, "Volume",
            juce::NormalisableRange<float>(0.f, 1.f, 0.01f), 0.7f));
        layout.add(std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{"mrt3AudioCfg", 1}, "MRT3 Audio CFG",
            juce::NormalisableRange<float>(0.f, 2.f, 0.1f), 1.2f));
        layout.add(std::make_unique<juce::AudioParameterChoice>(
            juce::ParameterID{"mrt3Role", 1}, "MRT3 Role", roleNames(), 0));
        layout.add(std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{"mrt3Gate", 1}, "Input gate", true));
        layout.add(std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{"mrt3GateDb", 1}, "Input Gate threshold",
            juce::NormalisableRange<float>(-90.f, -30.f, 1.f), -60.f));
        layout.add(std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{"mrt2InputStyle", 1}, "MRT2 Capture input style", false));
        return layout;
    }

    static juce::StringArray roleNames() {
        return {"Any (unconditioned)", "Bass", "Drums", "Other", "Bass + drums",
                "Bass + other", "Drums + other", "Bass + drums + other"};
    }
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
    void prepareToPlay(double sr, int) override {
        bridge.prepare(sr);
        applyRealtimeParameters();
        setLatencySamples(bridge.nominalLatencySamples());
        offline.store(false);
    }
    void releaseResources() override { bridge.shutdown(); }
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals noDenormals;
        applyRealtimeParameters(); // atomic parameter snapshots, no locks or allocations
        const bool nonRealtime = isNonRealtime();
        offline.store(nonRealtime);
        if (nonRealtime) {
            // The asynchronous live service cannot honour arbitrary-speed renders.
            bridge.setEnabled(false);
            buffer.clear();
            midi.clear();
            return;
        }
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
        tree.setProperty("temperature", temperatureParam->load(), nullptr);
        tree.setProperty("topK", static_cast<int>(topKParam->load()), nullptr);
        tree.setProperty("midi", midiParam->load() >= 0.5f, nullptr);
        tree.setProperty("gain", gainParam->load(), nullptr);
        tree.setProperty("mrt3AudioCfg", audioCfgParam->load(), nullptr);
        tree.setProperty("mrt3Role", static_cast<int>(roleParam->load()), nullptr);
        tree.setProperty("mrt3Gate", gateParam->load() >= 0.5f, nullptr);
        tree.setProperty("mrt3GateDb", gateDbParam->load(), nullptr);
        tree.setProperty("mrt2InputStyle", inputStyleParam->load() >= 0.5f, nullptr);
        tree.setProperty("prebufferFrames", bridge.prebufferFrames(), nullptr);
        juce::MemoryOutputStream stream(dest, false);
        tree.writeToStream(stream);
    }
    void setStateInformation(const void* data, int bytes) override {
        if (!data || bytes <= 0) return;
        const auto tree = juce::ValueTree::readFromData(data, static_cast<size_t>(bytes));
        if (!tree.hasType("MRTWindowsState")) return;
        // Keep previously saved MRTWindowsState sessions readable.
        bridge.setPrompt(tree.getProperty("prompt", "").toString().toStdString());
        restoreParameter("temperature", static_cast<float>(tree.getProperty("temperature", 1.0)), 1.f);
        restoreParameter("topK", static_cast<float>(tree.getProperty("topK", 40)), 40.f);
        restoreParameter("midi", static_cast<bool>(tree.getProperty("midi", false)) ? 1.f : 0.f, 0.f);
        restoreParameter("gain", static_cast<float>(tree.getProperty("gain", 0.7)), 0.7f);
        restoreParameter("mrt3AudioCfg", static_cast<float>(tree.getProperty("mrt3AudioCfg", 1.2)), 1.2f);
        restoreParameter("mrt3Role", static_cast<float>(tree.getProperty("mrt3Role", 0)), 0.f);
        restoreParameter("mrt3Gate", static_cast<bool>(tree.getProperty("mrt3Gate", true)) ? 1.f : 0.f, 1.f);
        restoreParameter("mrt3GateDb", static_cast<float>(tree.getProperty("mrt3GateDb", -60.0)), -60.f);
        restoreParameter("mrt2InputStyle", static_cast<bool>(tree.getProperty("mrt2InputStyle", false)) ? 1.f : 0.f, 0.f);
        applyRealtimeParameters();
        bridge.setPrebufferFrames(static_cast<int>(tree.getProperty("prebufferFrames", 2)));
        triggerAsyncUpdate();
    }

    void setPrebuffer(int frames) {
        bridge.setPrebufferFrames(frames);
        setLatencySamples(bridge.nominalLatencySamples());
    }
    // These methods are called only on the host message thread (editor/Timer).
    void selectWorker(WorkerProcess::Profile p) {
        if (worker.running() || p == selectedWorker) return;
        bridge.setEnabled(false);
        selectedWorker = p;
        endpoint_ = p == WorkerProcess::external ? 48329 : 0;
    }
    void startWorker() {
        if (selectedWorker == WorkerProcess::external || worker.running()) return;
        bridge.setEnabled(false);
        endpoint_ = 0;
        worker.start(selectedWorker);
        if (worker.running()) startTimerHz(5);
    }
    void stopWorker() {
        bridge.setEnabled(false);
        stopTimer();
        worker.stop();
        endpoint_ = selectedWorker == WorkerProcess::external ? 48329 : 0;
    }
    bool canConnect() const noexcept {
        return selectedWorker == WorkerProcess::external
            || worker.state() == WorkerProcess::State::ready;
    }
    WorkerProcess::Profile workerSelection() const noexcept { return selectedWorker; }
    const WorkerProcess& managedWorker() const noexcept { return worker; }

    RealtimeBridge bridge;
    juce::AudioProcessorValueTreeState parameters;
    std::atomic<bool> offline{false};

private:
    void timerCallback() override {
        worker.poll();
        if (worker.state() == WorkerProcess::State::ready) endpoint_ = worker.port();
        else if (!worker.running()) {
            bridge.setEnabled(false);
            endpoint_ = 0;
            stopTimer();
        }
    }
    WorkerProcess worker;
    WorkerProcess::Profile selectedWorker = WorkerProcess::external;
    void handleAsyncUpdate() override { setLatencySamples(bridge.nominalLatencySamples()); }
    void applyRealtimeParameters() noexcept {
        bridge.setRealtimeControls(temperatureParam->load(), static_cast<int>(topKParam->load()),
                                   midiParam->load() >= 0.5f);
        bridge.setGain(gainParam->load());
        bridge.setMrt3Controls(audioCfgParam->load(), static_cast<int>(roleParam->load()) - 1,
                               gateParam->load() >= 0.5f, gateDbParam->load());
        bridge.setMrt2InputStyle(inputStyleParam->load() >= 0.5f);
    }
    void restoreParameter(const char* id, float value, float fallback) {
        if (auto* p = parameters.getParameter(id)) {
            const auto& range = p->getNormalisableRange();
            const auto adjusted = juce::jlimit(range.start, range.end,
                                               std::isfinite(value) ? value : fallback);
            p->setValueNotifyingHost(p->convertTo0to1(adjusted));
        }
    }
    std::atomic<float>* temperatureParam = nullptr;
    std::atomic<float>* topKParam = nullptr;
    std::atomic<float>* midiParam = nullptr;
    std::atomic<float>* gainParam = nullptr;
    std::atomic<float>* audioCfgParam = nullptr;
    std::atomic<float>* roleParam = nullptr;
    std::atomic<float>* gateParam = nullptr;
    std::atomic<float>* gateDbParam = nullptr;
    std::atomic<float>* inputStyleParam = nullptr;
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit Editor(Processor& p) : AudioProcessorEditor(p), processor(p) {
        setSize(720, 722);
        title.setText("Magenta RealTime - Windows", juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(22.0f)));
        title.setColour(juce::Label::textColourId, juce::Colours::white);
        addAndMakeVisible(title);
        workerLabel.setText("Model / worker", juce::dontSendNotification);
        addAndMakeVisible(workerLabel);
        workerSelect.addItem("External worker (manual)", WorkerProcess::external);
        workerSelect.addItem("Echo (audio test)", WorkerProcess::echo);
        workerSelect.addItem("MRT2 Small - CUDA graph", WorkerProcess::mrt2Small);
        workerSelect.addItem("MRT2 Base - CUDA graph", WorkerProcess::mrt2Base);
        workerSelect.addItem("MRT3 BF16 - quality / slower", WorkerProcess::mrt3BF16);
        workerSelect.addItem("MRT3 FP8 - reference codec (exp.)", WorkerProcess::mrt3FP8);
        workerSelect.addItem("MRT3 FP8 - native-batch codec (exp.)", WorkerProcess::mrt3NativeBatch);
        workerSelect.setSelectedId(processor.workerSelection(), juce::dontSendNotification);
        workerSelect.onChange = [this] {
            processor.selectWorker(static_cast<WorkerProcess::Profile>(workerSelect.getSelectedId()));
        };
        addAndMakeVisible(workerSelect);
        workerButton.setButtonText("Start worker");
        workerButton.onClick = [this] {
            if (processor.managedWorker().running()) processor.stopWorker();
            else processor.startWorker();
        };
        addAndMakeVisible(workerButton);
        workerStatus.setMinimumHorizontalScale(0.65f);
        addAndMakeVisible(workerStatus);
        copyLogPath.setButtonText("Copy log path");
        copyLogPath.onClick = [this] {
            juce::SystemClipboard::copyTextToClipboard(processor.managedWorker().logPath());
        };
        addAndMakeVisible(copyLogPath);
        promptLabel.setText("Style prompt", juce::dontSendNotification);
        addAndMakeVisible(promptLabel);
        addAndMakeVisible(prompt);
        applyPromptButton.setButtonText("Apply");
        applyPromptButton.setEnabled(false);
        addAndMakeVisible(applyPromptButton);
        prompt.setInputRestrictions(1024);
        prompt.setTextToShowWhenEmpty("Describe an original musical style", juce::Colours::grey);
        setupSlider(temperature, temperatureLabel, "Temperature", 0.0, 3.0, 0.05);
        setupSlider(topK, topKLabel, "Top K", 1.0, 1024.0, 1.0);
        setupSlider(gain, gainLabel, "Volume", 0.0, 1.0, 0.01);
        setupSlider(audioCfg, audioCfgLabel, "MRT3 audio CFG", 0.0, 2.0, 0.1);
        setupSlider(gateDb, gateDbLabel, "Gate threshold (dB)", -90.0, -30.0, 1.0);
        roleLabel.setText("MRT3 role", juce::dontSendNotification);
        role.addItemList(Processor::roleNames(), 1);
        addAndMakeVisible(roleLabel);
        addAndMakeVisible(role);
        gate.setButtonText("Input gate (MRT2: audio or MIDI; MRT3: audio)");
        inputStyle.setButtonText("MRT2 capture input style (10 s, replaces prompt)");
        addAndMakeVisible(inputStyle);
        addAndMakeVisible(gate);
        addAndMakeVisible(inputLevel);
        prebufferLabel.setText("Output buffer", juce::dontSendNotification);
        prebuffer.addItem("1 frame (40 ms)", 1);
        prebuffer.addItem("2 frames (80 ms)", 2);
        prebuffer.setSelectedId(p.bridge.prebufferFrames(), juce::dontSendNotification);
        prebuffer.onChange = [this] { processor.setPrebuffer(prebuffer.getSelectedId()); };
        addAndMakeVisible(prebufferLabel);
        addAndMakeVisible(prebuffer);
        midi.setButtonText("MRT2 MIDI conditioning");
        addAndMakeVisible(midi);
        connect.setButtonText("Connect");
        addAndMakeVisible(connect);
        editStorage.setButtonText("Edit storage INI");
        editStorage.onClick = [] {
            try {
                const auto path = StoragePaths::configurationFile();
                if (!std::filesystem::exists(path))
                    StoragePaths::resolve().prepareEnvironment();
                const juce::File file(juce::String(path.wstring().c_str()));
                if (!file.startAsProcess()) {
                    juce::SystemClipboard::copyTextToClipboard(file.getFullPathName());
                    throw std::runtime_error("Could not open INI; its path was copied to the clipboard.");
                }
            } catch (const std::exception& e) {
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                                      "Storage settings", juce::String(e.what()));
            }
        };
        addAndMakeVisible(editStorage);
        status.setJustificationType(juce::Justification::centredLeft);
        status.setMinimumHorizontalScale(0.75f);
        addAndMakeVisible(status);
        addAndMakeVisible(metrics);
        addAndMakeVisible(audioMetrics);
        addAndMakeVisible(loadMetrics);
        addAndMakeVisible(latencyMetrics);

        const auto c = p.bridge.controls();
        prompt.setText(juce::String(c.prompt), false);
        using APVTS = juce::AudioProcessorValueTreeState;
        temperatureAttachment = std::make_unique<APVTS::SliderAttachment>(p.parameters, "temperature", temperature);
        topKAttachment = std::make_unique<APVTS::SliderAttachment>(p.parameters, "topK", topK);
        gainAttachment = std::make_unique<APVTS::SliderAttachment>(p.parameters, "gain", gain);
        midiAttachment = std::make_unique<APVTS::ButtonAttachment>(p.parameters, "midi", midi);
        audioCfgAttachment = std::make_unique<APVTS::SliderAttachment>(p.parameters, "mrt3AudioCfg", audioCfg);
        gateDbAttachment = std::make_unique<APVTS::SliderAttachment>(p.parameters, "mrt3GateDb", gateDb);
        roleAttachment = std::make_unique<APVTS::ComboBoxAttachment>(p.parameters, "mrt3Role", role);
        gateAttachment = std::make_unique<APVTS::ButtonAttachment>(p.parameters, "mrt3Gate", gate);
        inputStyleAttachment = std::make_unique<APVTS::ButtonAttachment>(p.parameters, "mrt2InputStyle", inputStyle);
        prompt.onTextChange = [this] { promptDirty = true; applyPromptButton.setEnabled(true); };
        const auto commitPrompt = [this] {
            processor.bridge.setPrompt(prompt.getText().toStdString());
            promptDirty = false;
            applyPromptButton.setEnabled(false);
        };
        prompt.onReturnKey = commitPrompt;
        applyPromptButton.onClick = commitPrompt;
        connect.onClick = [this] {
            if (processor.bridge.isEnabled()) processor.bridge.setEnabled(false);
            else if (processor.canConnect()) processor.bridge.setEnabled(true);
        };
        startTimerHz(5);
        timerCallback();
    }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff1b2029)); }
    void resized() override {
        auto r = getLocalBounds().reduced(20);
        title.setBounds(r.removeFromTop(32));
        r.removeFromTop(8);
        auto modelRow = r.removeFromTop(30);
        workerLabel.setBounds(modelRow.removeFromLeft(124));
        workerButton.setBounds(modelRow.removeFromRight(118));
        modelRow.removeFromRight(8);
        workerSelect.setBounds(modelRow);
        auto workerRow = r.removeFromTop(28);
        copyLogPath.setBounds(workerRow.removeFromRight(118));
        workerRow.removeFromRight(8);
        workerStatus.setBounds(workerRow);
        r.removeFromTop(8);
        promptLabel.setBounds(r.removeFromTop(22));
        auto promptRow = r.removeFromTop(30);
        applyPromptButton.setBounds(promptRow.removeFromRight(80));
        promptRow.removeFromRight(8);
        prompt.setBounds(promptRow);
        r.removeFromTop(8);
        row(r, temperatureLabel, temperature);
        row(r, topKLabel, topK);
        row(r, gainLabel, gain);
        row(r, prebufferLabel, prebuffer);
        midi.setBounds(r.removeFromTop(30));
        inputStyle.setBounds(r.removeFromTop(30));
        row(r, audioCfgLabel, audioCfg);
        row(r, roleLabel, role);
        gate.setBounds(r.removeFromTop(30));
        row(r, gateDbLabel, gateDb);
        inputLevel.setBounds(r.removeFromTop(26));
        auto connectionRow = r.removeFromTop(32);
        connect.setBounds(connectionRow.removeFromLeft(130));
        editStorage.setBounds(connectionRow.removeFromRight(160));
        status.setBounds(r.removeFromTop(28));
        metrics.setBounds(r.removeFromTop(24));
        audioMetrics.setBounds(r.removeFromTop(24));
        loadMetrics.setBounds(r.removeFromTop(24));
        latencyMetrics.setBounds(r.removeFromTop(24));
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
        label.setBounds(line.removeFromLeft(154));
        control.setBounds(line);
    }
    void timerCallback() override {
        auto& b = processor.bridge;
        connect.setButtonText(b.isEnabled() ? "Disconnect" : "Connect");
        connect.setEnabled(b.state() != RealtimeBridge::State::unsupportedRate
                           && b.state() != RealtimeBridge::State::stopped && !processor.offline.load()
                           && (b.isEnabled() || processor.canConnect()));
        const auto& worker = processor.managedWorker();
        const bool external = processor.workerSelection() == WorkerProcess::external;
        workerSelect.setEnabled(!worker.running());
        workerSelect.setSelectedId(processor.workerSelection(), juce::dontSendNotification);
        workerButton.setEnabled(!external && (!processor.offline.load() || worker.running()));
        workerButton.setButtonText(worker.running() ? "Stop worker" : "Start worker");
        workerStatus.setText(external ? juce::String("External: localhost:48329") : worker.status(),
                             juce::dontSendNotification);
        copyLogPath.setEnabled(worker.logPath().isNotEmpty());
        status.setText(processor.offline.load() ? juce::String("Offline render unsupported; use real-time capture.")
                                               : juce::String(b.statusDetail()), juce::dontSendNotification);
        prebuffer.setEnabled(!b.isEnabled());
        if (!promptDirty && !prompt.hasKeyboardFocus(true)) {
            const auto current = juce::String(b.controls().prompt);
            if (prompt.getText() != current) prompt.setText(current, false);
        }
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
        const float peak = b.inputPeak();
        inputLevel.setText(peak > 0.00001f
            ? "Input peak: " + juce::String(20.f * std::log10(peak), 1) + " dBFS"
            : juce::String("Input peak: silence - check device, routing and input mute"),
            juce::dontSendNotification);
        const float rate = b.hostSampleRate();
        latencyMetrics.setText("Host: " + juce::String(rate / 1000.f, 1) + " kHz  |  Nominal latency: "
            + juce::String(rate > 0 ? b.nominalLatencySamples() * 1000.f / rate : 0.f, 1)
            + " ms  |  Start late: "
            + juce::String(rate > 0 ? static_cast<float>(b.startupLateSamples()) * 1000.f / rate : 0.f, 1)
            + " ms", juce::dontSendNotification);
    }
    Processor& processor;
    juce::Label title, workerLabel, workerStatus, promptLabel, temperatureLabel, topKLabel, gainLabel, prebufferLabel, status, metrics, audioMetrics, loadMetrics, latencyMetrics;
    juce::Label audioCfgLabel, roleLabel, gateDbLabel, inputLevel;
    juce::ComboBox prebuffer, workerSelect, role;
    juce::TextEditor prompt;
    juce::Slider temperature, topK, gain, audioCfg, gateDb;
    juce::ToggleButton midi, gate, inputStyle;
    juce::TextButton connect, applyPromptButton, workerButton, copyLogPath, editStorage;
    bool promptDirty = false;
    // Attachments are destroyed before their controls.
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> temperatureAttachment, topKAttachment, gainAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> audioCfgAttachment, gateDbAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> roleAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> midiAttachment, gateAttachment, inputStyleAttachment;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new mrtwin::Processor(); }
