// SPDX-License-Identifier: Apache-2.0
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#include <filesystem>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;

bool isDPath(const fs::path& path) {
    const auto raw = path.wstring();
    constexpr wchar_t slash = L'\\';
    const size_t start = raw.size() >= 4 && raw[0] == slash && raw[1] == slash
        && raw[2] == L'?' && raw[3] == slash ? 4 : 0;
    return raw.size() >= start + 3 && (raw[start] == L'D' || raw[start] == L'd')
        && raw[start+1] == L':' && (raw[start+2] == slash || raw[start+2] == L'/');
}

juce::File settingsFile() {
    const auto env = juce::SystemStats::getEnvironmentVariable("MRT_DATA_ROOT", {});
    if (env.isEmpty())
        throw std::runtime_error("Activate windows/scripts/use-storage.ps1 before launching the standalone app.");
    const fs::path root(env.toWideCharPointer());
    if (!root.is_absolute() || !isDPath(root))
        throw std::runtime_error("MRT_DATA_ROOT must be an absolute D: path.");
    const auto resolvedRoot = fs::canonical(root);
    if (!isDPath(resolvedRoot))
        throw std::runtime_error("MRT_DATA_ROOT resolves outside D:.");
    const auto folder = resolvedRoot / "standalone";
    if (!isDPath(fs::weakly_canonical(folder)))
        throw std::runtime_error("Standalone settings folder resolves outside D:.");
    fs::create_directories(folder);
    const auto resolvedFolder = fs::canonical(folder);
    if (!isDPath(resolvedFolder))
        throw std::runtime_error("Standalone settings folder resolves outside D:.");
    const auto path = resolvedFolder / "MagentaRTWindows.settings";
    // Reject existing symlinks and other non-regular settings files.
    const auto status = fs::symlink_status(path);
    if (fs::exists(status) && (!fs::is_regular_file(status) || !isDPath(fs::canonical(path))))
        throw std::runtime_error("Invalid standalone settings file.");
    return juce::File(juce::String(path.wstring().c_str()));
}

class MrtStandaloneApp final : public juce::JUCEApplication {
public:
    const juce::String getApplicationName() override { return "Magenta RealTime Windows"; }
    const juce::String getApplicationVersion() override { return JucePlugin_VersionString; }
    bool moreThanOneInstanceAllowed() override { return false; }
    void initialise(const juce::String&) override {
        try {
            const auto path = settingsFile();
            juce::PropertiesFile::Options options;
            options.applicationName = getApplicationName();
            options.filenameSuffix = ".settings";
            options.millisecondsBeforeSaving = 1000;
            settings = std::make_unique<juce::PropertiesFile>(path, options);
            if (!settings->isValidFile())
                throw std::runtime_error("Could not load standalone settings on D:.");
            // The standard JUCE preset dialog starts on D:, not Documents.
            const auto last = settings->getValue("lastStateFile");
            if (last.isEmpty() || !isDPath(fs::path(last.toWideCharPointer())))
                settings->setValue("lastStateFile", path.getSiblingFile("presets").getFullPathName());
            window = std::make_unique<juce::StandaloneFilterWindow>(
                getApplicationName(),
                juce::LookAndFeel::getDefaultLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId),
                settings.get(), false);
            window->setVisible(true);
        } catch (const std::exception& e) {
            setApplicationReturnValue(1);
            juce::NativeMessageBox::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                getApplicationName(), juce::String(e.what()), nullptr,
                juce::ModalCallbackFunction::create([](int) { juce::JUCEApplicationBase::quit(); }));
        }
    }
    void systemRequestedQuit() override {
        if (window) window->pluginHolder->savePluginState();
        if (juce::ModalComponentManager::getInstance()->cancelAllModalComponents()) {
            juce::Timer::callAfterDelay(100, [] {
                if (auto* app = juce::JUCEApplicationBase::getInstance()) app->systemRequestedQuit();
            });
        } else {
            quit();
        }
    }
    void shutdown() override {
        window.reset(); // window/device state is flushed into the property set first
        if (settings) settings->saveIfNeeded();
        settings.reset();
    }
private:
    std::unique_ptr<juce::PropertiesFile> settings;
    std::unique_ptr<juce::StandaloneFilterWindow> window;
};
}

JUCE_CREATE_APPLICATION_DEFINE(MrtStandaloneApp)
