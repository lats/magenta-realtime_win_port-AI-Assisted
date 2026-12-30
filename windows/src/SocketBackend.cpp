// SPDX-License-Identifier: Apache-2.0
#include "SocketBackend.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mrtwin {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t maxMetadata = 65536;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);

void transfer(juce::StreamingSocket& socket, void* bytes, size_t size,
              bool reading, SessionStop stop, Clock::time_point deadline) {
    auto* ptr = static_cast<char*>(bytes);
    while (size) {
        if (stop.stop_requested()) throw std::runtime_error("Worker stopped.");
        if (Clock::now() >= deadline) throw std::runtime_error("Worker response timed out.");
        const auto ready = socket.waitUntilReady(reading, 20);
        if (ready < 0) throw std::runtime_error("Worker connection closed.");
        if (ready == 0) continue;
        const int count = static_cast<int>(std::min<size_t>(size, 4096));
        const int n = reading ? socket.read(ptr, count, false) : socket.write(ptr, count);
        if (n <= 0) throw std::runtime_error("Worker connection lost.");
        ptr += n;
        size -= static_cast<size_t>(n);
    }
}
}

void SocketBackend::connect(SessionStop stop) {
    disconnect();
    if (stop.stop_requested()) throw std::runtime_error("Worker stopped.");
    const auto port = port_.load();
    if (port < 1 || port > 65535) throw std::runtime_error("Start the selected managed worker first.");
    socket_ = std::make_unique<juce::StreamingSocket>();
    if (!socket_->connect("127.0.0.1", port, 500))
        throw std::runtime_error("No worker listening on localhost:" + std::to_string(port));
    seq_ = 0;
    detail_ = "Connected";
}

void SocketBackend::process(const FrameRequest& req, AudioFrame& result, SessionStop stop) {
    if (!socket_) throw std::runtime_error("No worker connection.");
    seq_ = (seq_ + 1) & 0x7fffffff;
    auto object = juce::var(new juce::DynamicObject());
    auto* metadata = object.getDynamicObject();
    metadata->setProperty("seq", static_cast<int>(seq_));
    metadata->setProperty("prompt", juce::String::fromUTF8(req.controls.prompt.data(),
                                                          static_cast<int>(req.controls.prompt.size())));
    metadata->setProperty("temperature", req.controls.temperature);
    metadata->setProperty("top_k", req.controls.topK);
    // Optional extension; older workers ignore this object.
    auto mrt3 = juce::var(new juce::DynamicObject());
    auto* a2a = mrt3.getDynamicObject();
    a2a->setProperty("audio_cfg", req.controls.mrt3AudioCfg);
    a2a->setProperty("role", req.controls.mrt3Role);
    a2a->setProperty("silence_gate", req.controls.mrt3Gate);
    a2a->setProperty("gate_db", req.controls.mrt3GateDb);
    metadata->setProperty("mrt3", mrt3);
    auto mrt2 = juce::var(new juce::DynamicObject());
    auto* m2 = mrt2.getDynamicObject();
    m2->setProperty("silence_gate", req.controls.mrt3Gate);
    m2->setProperty("gate_db", req.controls.mrt3GateDb);
    m2->setProperty("input_style", req.controls.mrt2InputStyle);
    metadata->setProperty("mrt2", mrt2);
    juce::Array<juce::var> notes;
    for (int note : req.notes) notes.add(note);
    metadata->setProperty("notes", juce::var(notes));
    auto json = juce::JSON::toString(object, true).toStdString();
    if (json.empty() || json.size() > maxMetadata) throw std::runtime_error("Invalid request metadata.");
    std::array<char, 8> header{'M','R','T','1',0,0,0,0};
    const auto size = static_cast<std::uint32_t>(json.size());
    std::memcpy(header.data() + 4, &size, 4);
    auto input = req.audio;
    const auto deadline = Clock::now() + std::chrono::seconds(15);
    transfer(*socket_, header.data(), header.size(), false, stop, deadline);
    transfer(*socket_, json.data(), json.size(), false, stop, deadline);
    transfer(*socket_, input.data(), sizeof(input), false, stop, deadline);
    transfer(*socket_, header.data(), header.size(), true, stop, deadline);
    if (std::memcmp(header.data(), "MRO1", 4) != 0)
        throw std::runtime_error("Invalid worker protocol magic.");
    std::uint32_t n{};
    std::memcpy(&n, header.data() + 4, 4);
    if (n == 0 || n > maxMetadata) throw std::runtime_error("Invalid worker response length.");
    std::string response(n, '\0');
    transfer(*socket_, response.data(), response.size(), true, stop, deadline);
    const auto decoded = juce::JSON::parse(juce::String::fromUTF8(response.data(), static_cast<int>(n)));
    if (!decoded.isObject() || static_cast<int>(decoded.getProperty("seq", -1)) != static_cast<int>(seq_))
        throw std::runtime_error("Invalid worker response sequence.");
    if (!static_cast<bool>(decoded.getProperty("ok", false)))
        throw std::runtime_error(decoded.getProperty("error", "Worker error").toString().toStdString());
    const auto status = decoded.getProperty("status", {}).toString();
    detail_ = status.isNotEmpty() ? status.toStdString()
        : "Streaming: " + decoded.getProperty("model", "unknown").toString().toStdString();
    transfer(*socket_, result.data(), sizeof(result), true, stop, deadline);
}

void SocketBackend::disconnect() noexcept {
    if (socket_) socket_->close();
    socket_.reset();
}
}
