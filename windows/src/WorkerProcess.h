// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <juce_core/juce_core.h>
#include <memory>

namespace mrtwin {
// UI/message-thread control plane. No process, file or socket operations are
// performed on the audio callback. The owned Windows Job kills descendants
// on stop, processor destruction, or abnormal host termination.
class WorkerProcess {
public:
    enum Profile { external = 1, echo, mrt2Small, mrt2Base, mrt3BF16, mrt3FP8, mrt3NativeBatch };
    enum class State { idle, starting, ready, failed };
    WorkerProcess();
    ~WorkerProcess();
    WorkerProcess(const WorkerProcess&) = delete;
    WorkerProcess& operator=(const WorkerProcess&) = delete;

    void start(Profile profile);
    void poll();
    void stop() noexcept;
    State state() const noexcept;
    bool running() const noexcept;
    int port() const noexcept;
    juce::String status() const;
    juce::String logPath() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
