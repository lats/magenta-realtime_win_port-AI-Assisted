// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "InferenceBackend.h"
#include <juce_core/juce_core.h>
#include <memory>

namespace mrtwin {
class SocketBackend final : public InferenceBackend {
public:
    explicit SocketBackend(const std::atomic<int>& port) : port_(port) {}
    void connect(SessionStop) override;
    void process(const FrameRequest&, AudioFrame&, SessionStop) override;
    std::string description() const override { return detail_; }
    void disconnect() noexcept override;
private:
    const std::atomic<int>& port_;
    std::unique_ptr<juce::StreamingSocket> socket_;
    std::uint32_t seq_ = 0;
    std::string detail_;
};
}
