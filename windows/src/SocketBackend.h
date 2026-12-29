// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "InferenceBackend.h"
#include <juce_core/juce_core.h>
#include <memory>

namespace mrtwin {
class SocketBackend final : public InferenceBackend {
public:
    void connect(std::stop_token) override;
    void process(const FrameRequest&, AudioFrame&, std::stop_token) override;
    std::string description() const override { return detail_; }
    void disconnect() noexcept override;
private:
    std::unique_ptr<juce::StreamingSocket> socket_;
    std::uint32_t seq_ = 0;
    std::string detail_;
};
}
