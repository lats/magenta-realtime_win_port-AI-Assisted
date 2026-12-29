// SPDX-License-Identifier: Apache-2.0
#include "WorkerProcess.h"
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <cstddef>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace mrtwin {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE h) : value(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
    ~Handle() { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& other) noexcept : value(other.value) { other.value = nullptr; }
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) { reset(); value = other.value; other.value = nullptr; }
        return *this;
    }
    void reset() noexcept { if (value) CloseHandle(value); value = nullptr; }
    HANDLE get() const noexcept { return value; }
    explicit operator bool() const noexcept { return value != nullptr; }
private:
    HANDLE value = nullptr;
};

[[noreturn]] void winError(const char* what) {
    const auto error = GetLastError();
    throw std::runtime_error(std::string(what) + " (Windows error " + std::to_string(error) + ")");
}

bool onD(const fs::path& p) {
    const auto raw = p.wstring();
    constexpr wchar_t slash = L'\\';
    const size_t start = raw.size() >= 4 && raw[0] == slash && raw[1] == slash
        && raw[2] == L'?' && raw[3] == slash ? 4 : 0;
    return raw.size() >= start + 3 && (raw[start] == L'D' || raw[start] == L'd')
        && raw[start+1] == L':' && (raw[start+2] == slash || raw[start+2] == L'/');
}

fs::path verifiedD(const fs::path& path) {
    if (!path.is_absolute() || !onD(path))
        throw std::runtime_error("Managed worker requires absolute D: project paths.");
    const auto resolved = fs::canonical(path);
    if (!onD(resolved)) throw std::runtime_error("Project path resolves outside D:.");
    return resolved;
}

fs::path envPath(const char* name) {
    const auto value = juce::SystemStats::getEnvironmentVariable(name, {});
    if (value.isEmpty())
        throw std::runtime_error("Launch the host or DAW from PowerShell after use-storage.ps1.");
    return verifiedD(fs::path(value.toWideCharPointer()));
}

// Quote for the Windows C runtime argv parser, not the shell.
std::wstring quote(const std::wstring& arg) {
    std::wstring result = L"\"";
    size_t slashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'"') {
            result.append(slashes * 2 + 1, L'\\');
        } else {
            result.append(slashes, L'\\');
        }
        slashes = 0;
        result += c;
    }
    result.append(slashes * 2, L'\\');
    result += L'"';
    return result;
}

juce::String pathString(const fs::path& path) {
    return juce::String(path.wstring().c_str());
}

struct Arguments {
    const wchar_t* model;
    std::vector<std::wstring> options;
};
Arguments profileArgs(WorkerProcess::Profile p) {
    switch (p) {
        case WorkerProcess::echo: return {L"echo", {}};
        case WorkerProcess::mrt2Small: return {L"mrt2_small", {L"--mrt2-mode", L"graph"}};
        case WorkerProcess::mrt2Base: return {L"mrt2_base", {L"--mrt2-mode", L"graph"}};
        case WorkerProcess::mrt3BF16:
        case WorkerProcess::mrt3FP8:
        case WorkerProcess::mrt3NativeBatch: {
            // FP8 is opt-in; the reference decoder was steadier in sustained
            // RTX 4060 tests. Never silently request decoder graph capture.
            Arguments result{L"mrt3", {L"--mrt3-encoder-mode", L"graph",
                L"--mrt3-token-mode", L"graph", L"--mrt3-logit-mode", L"sliced",
                L"--mrt3-qkv-mode", L"fused", L"--mrt3-output-trim-db", L"-12"}};
            if (p != WorkerProcess::mrt3BF16)
                result.options.insert(result.options.end(), {L"--mrt3-fp8-mode", L"temporal-depth"});
            if (p == WorkerProcess::mrt3NativeBatch)
                result.options.insert(result.options.end(), {L"--mrt3-decoder-opt", L"native-batch"});
            return result;
        }
        default: throw std::invalid_argument("Select a managed worker model.");
    }
}

class HandleList {
public:
    HandleList(HANDLE* handles, size_t count) {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        if (bytes == 0) winError("Could not size child handle list");
        storage.resize(bytes);
        list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        if (!InitializeProcThreadAttributeList(list, 1, 0, &bytes)) {
            list = nullptr;
            winError("Could not create child handle list");
        }
        if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handles, count * sizeof(HANDLE), nullptr, nullptr)) {
            const auto error = GetLastError();
            DeleteProcThreadAttributeList(list);
            list = nullptr;
            SetLastError(error);
            winError("Could not set child handle list");
        }
    }
    ~HandleList() { if (list) DeleteProcThreadAttributeList(list); }
    LPPROC_THREAD_ATTRIBUTE_LIST get() const noexcept { return list; }
private:
    std::vector<std::byte> storage;
    LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
};
}

struct WorkerProcess::Impl {
    State current = State::idle;
    Handle lease, job, process;
    DWORD pid = 0;
    int listeningPort = 0;
    fs::path marker, log;
    juce::String expectedModel, detail = "External worker: localhost:48329";
    Clock::time_point started{};

    void cleanup() noexcept {
        // Kill only this explicitly launched process tree. Never touch a
        // manually started worker or another DAW's unrelated process.
        if (job) TerminateJobObject(job.get(), 1);
        job.reset(); // KILL_ON_JOB_CLOSE also covers abnormal host exit.
        // Bound the wait; cleanup never blocks indefinitely on a driver.
        if (process) WaitForSingleObject(process.get(), 250);
        process.reset();
        lease.reset();
        listeningPort = 0;
        pid = 0;
        if (!marker.empty()) {
            std::error_code ignored;
            fs::remove(marker, ignored);
        }
    }

    void fail(juce::String message) {
        cleanup();
        current = State::failed;
        detail = std::move(message);
    }
};

WorkerProcess::WorkerProcess() : impl_(std::make_unique<Impl>()) {}
WorkerProcess::~WorkerProcess() { impl_->cleanup(); }
WorkerProcess::State WorkerProcess::state() const noexcept { return impl_->current; }
bool WorkerProcess::running() const noexcept {
    return state() == State::starting || state() == State::ready;
}
int WorkerProcess::port() const noexcept { return impl_->listeningPort; }
juce::String WorkerProcess::status() const { return impl_->detail; }
juce::String WorkerProcess::logPath() const { return pathString(impl_->log); }

void WorkerProcess::start(Profile profile) {
    if (running()) return;
    impl_->current = State::starting;
    impl_->detail = "Starting managed worker...";
    impl_->log.clear();
    impl_->marker.clear();
    try {
        const auto args = profileArgs(profile);
        const auto root = envPath("MRT_DATA_ROOT");
        const auto windowsDir = envPath("MRT_WINDOWS_DIR");
        // Always insist on this checkout's activated venv, not an arbitrary executable.
        const auto python = verifiedD(windowsDir / ".venv" / "Scripts" / "python.exe");
        if (envPath("MRT_PYTHON") != python)
            throw std::runtime_error("Activated Python does not match this checkout's D: venv.");
        const auto script = verifiedD(windowsDir / "worker.py");
        if (!fs::is_regular_file(python) || !fs::is_regular_file(script))
            throw std::runtime_error("Missing worker.py or D: venv; run setup-worker.ps1.");
        const auto proposed = root / "worker-logs";
        if (!onD(fs::weakly_canonical(proposed)))
            throw std::runtime_error("Worker log folder resolves outside D:.");
        fs::create_directories(proposed);
        const auto folder = verifiedD(proposed);
        const auto id = juce::Uuid().toString().toStdString();
        impl_->log = folder / ("worker-" + id + ".log");
        impl_->marker = folder / ("worker-" + id + ".ready.json");
        impl_->expectedModel = juce::String(args.model);

        // A single managed worker across standalone/VST instances in this
        // Windows session. Existing external/manual workers are not killed
        // or probed; the user must avoid competing for VRAM.
        SetLastError(ERROR_SUCCESS);
        const HANDLE lease = CreateMutexW(nullptr, FALSE, L"Local\\MagentaRTWindows.ManagedWorker.v1");
        const auto leaseError = GetLastError();
        impl_->lease = Handle(lease);
        if (!impl_->lease) winError("Could not create managed-worker lease");
        if (leaseError == ERROR_ALREADY_EXISTS)
            throw std::runtime_error("Another Magenta managed worker is running. Stop it first.");

        impl_->job = Handle(CreateJobObjectW(nullptr, nullptr));
        if (!impl_->job) winError("Could not create worker job");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(impl_->job.get(), JobObjectExtendedLimitInformation,
                                     &limits, sizeof(limits))) winError("Could not configure worker job");

        SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        Handle log(CreateFileW(impl_->log.c_str(), GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!log) winError("Could not create D: worker log");
        Handle input(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
            &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!input) winError("Could not open worker stdin");
        HANDLE handles[] = { log.get(), input.get() };
        HandleList inherited(handles, 2);

        std::vector<std::wstring> argv{python.wstring(), L"-B", L"-u", script.wstring(),
            L"--model", args.model, L"--port", L"0", L"--ready-file", impl_->marker.wstring()};
        argv.insert(argv.end(), args.options.begin(), args.options.end());
        std::wstring command;
        for (const auto& arg : argv) {
            if (!command.empty()) command += L' ';
            command += quote(arg);
        }
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = input.get();
        startup.StartupInfo.hStdOutput = log.get();
        startup.StartupInfo.hStdError = log.get();
        startup.lpAttributeList = inherited.get();
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, TRUE,
                CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT,
                nullptr, windowsDir.c_str(), &startup.StartupInfo, &process))
            winError("Could not start Python");
        impl_->process = Handle(process.hProcess);
        Handle thread(process.hThread);
        impl_->pid = process.dwProcessId;
        if (!AssignProcessToJobObject(impl_->job.get(), impl_->process.get())) {
            const auto error = GetLastError();
            TerminateProcess(impl_->process.get(), 1); // still suspended; no orphan
            SetLastError(error);
            winError("Host disallows isolated worker job; use external worker mode");
        }
        if (ResumeThread(thread.get()) == static_cast<DWORD>(-1)) winError("Could not resume worker");
        impl_->started = Clock::now();
        impl_->detail = "Loading " + impl_->expectedModel + " (see D: worker log)";
    } catch (const std::exception& e) {
        impl_->fail(juce::String(e.what()));
    }
}

void WorkerProcess::poll() {
    if (!running()) return;
    DWORD code = 0;
    if (WaitForSingleObject(impl_->process.get(), 0) != WAIT_TIMEOUT) {
        GetExitCodeProcess(impl_->process.get(), &code);
        impl_->fail("Worker exited (" + juce::String(static_cast<juce::int64>(code)) + "); see log.");
        return;
    }
    if (state() != State::starting) return;
    if (Clock::now() - impl_->started > std::chrono::minutes(15)) {
        impl_->fail("Worker startup timed out; see log.");
        return;
    }
    try {
        if (!fs::is_regular_file(impl_->marker)) return;
        const auto marker = verifiedD(impl_->marker);
        if (fs::file_size(marker) > 16384) throw std::runtime_error("Invalid readiness marker size.");
        const auto info = juce::JSON::parse(juce::File(pathString(marker)).loadFileAsString());
        if (!info.isObject()) return; // marker may still be written by Python
        const auto pid = static_cast<juce::int64>(info.getProperty("pid", 0));
        const auto port = static_cast<int>(info.getProperty("port", 0));
        // Windows venv redirector executables may spawn the actual interpreter
        // as a child with a different PID. Accept only our job's live member.
        BOOL belongs = FALSE;
        if (pid > 0 && pid <= static_cast<juce::int64>(MAXDWORD)) {
            Handle reporter(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid)));
            if (reporter) IsProcessInJob(reporter.get(), impl_->job.get(), &belongs);
        }
        if (!belongs || port < 1 || port > 65535
            || info.getProperty("model", "").toString() != impl_->expectedModel)
            throw std::runtime_error("Worker readiness marker did not match the owned process.");
        impl_->listeningPort = port;
        impl_->current = State::ready;
        impl_->detail = "Ready: " + info.getProperty("actual_model", impl_->expectedModel).toString()
            + " — click Connect";
    } catch (const std::exception& e) {
        impl_->fail(juce::String(e.what()));
    }
}

void WorkerProcess::stop() noexcept {
    impl_->cleanup();
    impl_->current = State::idle;
    impl_->detail = "Managed worker stopped.";
}
}
