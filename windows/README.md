# Windows port — development guide

Native Windows x64 JUCE standalone and VST3 host, with the Magenta RealTime
PyTorch implementation in a separate local Python process. This is not a
finished port or a drop-in replacement for the upstream applications yet.
The root CMake build and macOS application targets are unchanged.

## Architecture

```text
DAW / Windows audio device and MIDI
    -> JUCE AudioProcessor (real-time callback)
    -> upstream SPSC ring buffer, MIDI onset tracker
    -> C++ inference thread
    -> local binary TCP frames (127.0.0.1:48329)
    -> Python worker -> PyTorch / CUDA, SpectroStream, MusicCoCa
    -> C++ output ring -> JUCE callback -> stereo output
```

The callback performs no network operations, Python calls, allocations, or
mutex acquisitions. The bridge sends 1920 stereo samples (40 ms at 48 kHz)
per request. Host-rate stereo samples are converted on the inference thread
with persistent SpeexDSP filters; 48 kHz bypasses SRC entirely. Upstream MIDI
onset latching is retained. A small shared ring
buffer fix acquires the consumer cursor before the producer reuses storage.

The worker loads one model per process. MRT2 defaults to the pinned fork's incremental `decode_stream` and
functional `step_f` API, caching style/note conditioning until it changes.
The original overlap-save `generate(..., frames=1, state=...)` path remains
available via `--mrt2-mode reference`. The incremental codec has one frame
of lookahead; the reference path's first three frames may be silent. MRT3 uses `A2AEngine.process` with a 40 ms audio input frame and
persistent engine state. BF16 CUDA is the baseline; MRT2 captures its incremental Depthformer after
eager cache warmup, while MRT3 supports CUDA graphs for multiple stages
and optional experimental FP8 projections. Unsupported or failed graph
captures can fall back to eager execution where possible. A fatal CUDA error
can still require restarting the worker. Changing text embeds the prompt on CPU
and can interrupt real-time delivery.

Pinned [SpeexDSP 1.2.1](https://github.com/xiph/speexdsp/tree/1b28a0f61bc31162979e1f26f3981fc3637095c8):
only the floating-point stereo resampler is statically linked, with
project-prefixed symbols. Its license is in third_party/speexdsp-COPYING.txt
and copied alongside the built targets.
Pinned JUCE: 8.0.10 (`3af3ce009f6a02f6fa651008fffb5b41743a9fab`).
Pinned [PyTorch fork](https://github.com/multimodalart/magenta-realtime-torch/tree/a67c9901523efaeb0b7fae3943547e0e809c0341).
No Python/LibTorch/CUDA headers are required to build the host.

## D: project storage policy

On Windows, keep the checkout on D:. By default project data is placed in
a sibling directory named `MagentaRTWindows` (for example
`D:\SoftTools\MagentaMST\MagentaRTWindows`). Set an alternative D: path
with `$env:MRT_DATA_ROOT = 'D:\MagentaRTWindows'` before activation.
No checkout/build/model/cache paths should be placed on C:.

Stop all workers, DAWs using the plugin and active checkpoint downloads
before migrating. From the repository root:

```powershell
# Preview migration of the previously recommended LOCALAPPDATA directory:
py -3.12 -B .\windows\storage.py migrate --dry-run
# Copy, verify SHA-256, then remove only the verified source files:
py -3.12 -B .\windows\storage.py migrate
# Activate D: storage for this PowerShell session:
. .\windows\scripts\use-storage.ps1
```

Use `--keep-source` to verify a copy without deleting the originals, or
`--source 'C:\MRT'` only if that is a separate old Magenta project folder
you actually used. Conflicts and links abort migration without overwriting
a destination. The script migrates project data, not unrelated/shared
application caches or system files.

### Configurable storage (standalone, VST3 and command line)

The build/first launch creates an untracked local configuration file,
`windows/mrt-storage.ini`, if absent. It is never overwritten by builds
or Git pulls. Edit it using the editor's **Edit storage INI** button or
any text editor. For example:

```ini
[storage]
data_root = D:\SoftTools\MagentaMST\MagentaRTWindows
```

Use an absolute D: path without quotes. By default the data directory is
the same `MagentaRTWindows` sibling of the repository used before this
change. The standalone and VST3 have the checkout's Windows directory
compiled in; they automatically read the INI and locate
`windows/.venv/Scripts/python.exe`. The standalone can now be
double-clicked after a build, or loaded from a normal DAW launch, without
first activating PowerShell. The local checkout and venv must remain at
their build location; rebuild if you relocate the checkout. The binaries
are not yet a self-contained installer.

Existing explicit process environment overrides `MRT_DATA_ROOT` and
`MRT_WINDOWS_DIR` still take precedence for development; `MRT_PYTHON`,
if supplied, must match that checkout's venv. To use a newly edited INI,
close the standalone/DAW and workers, then start them from Explorer or a
fresh, unactivated shell. In a previously activated PowerShell, clear
`$env:MRT_DATA_ROOT` before dot-sourcing again. Changing the INI creates
the new D: folder/cache layout, but **does not move or delete existing
checkpoints, settings or other data**. Copy/move needed data separately
with all workers stopped, or keep the existing path.

Dot-source `use-storage.ps1` for command-line downloads, manual worker
launches and tests; setup-worker.ps1 and build.ps1 activate it themselves.
It reads the same storage INI, sets `$Assets`, `$MRT3Assets`, `$Style`,
`$Py` and routes known Hugging Face, Python, pip, CUDA, PyTorch and build
temporary/cache locations to D:. The C++ host uses the identical
`storage-layout.json` mapping baked into its binary. Standalone applies
these only to its own process; VST3 supplies an explicit environment block
to its managed worker without changing the parent DAW. Direct CUDA workers
also enforce D: paths and configure the caches.

The custom standalone stores device/plugin/window settings in
`<data_root>\standalone\MagentaRTWindows.settings`, not AppData. Non-D:
paths (including junctions that resolve outside D:) are rejected; choose D:
for manually saved presets. No global environment or registry changes.
This routing does not control unrelated OS/driver/DAW writes or
third-party software ignoring the configured variables. Use a D: plugin
scan path if supported by your DAW.

## 1. Prerequisites

- Windows 10/11 x64, current NVIDIA driver for CUDA 12.8 wheels, RTX 40-series.
- Visual Studio 2022 Build Tools or IDE with **Desktop development with C++**,
  MSVC v143 and a Windows SDK. CMake 3.27 or newer, Git, Python 3.12 x64.
- Sufficient disk space for model weights, PyTorch and build products.
  32 GB system RAM is the intended development target; available VRAM and
  GPU performance depend on the specific RTX card and other applications.
  The RTX 4060 (8 GB) is the measured development GPU; see the performance
  sections below. Minimum VRAM and performance on other devices are not established.

Run from repository root in PowerShell:

```powershell
.\windows\scripts\build.ps1
```

If execution policy prevents running a local script, review it first and
use a process-scoped execution policy (not a permanent system change).
The CMake configuration downloads pinned JUCE and SpeexDSP sources inside the D: build directory; alternatively
pass `-JucePath D:\path\to\JUCE` for an existing matching checkout, and/or `-SpeexPath D:\path\to\speexdsp`.
No system-wide DSP installation is needed.

Expected output folders:

```text
windows/build/MRTWindows_artefacts/Release/Standalone/
windows/build/MRTWindows_artefacts/Release/VST3/
```

Launch the standalone directly from Explorer, or from any PowerShell:

```powershell
& (Get-ChildItem .\windows\build\MRTWindows_artefacts\Release\Standalone -Filter *.exe | Select-Object -First 1).FullName
```

Or copy the entire generated `.vst3`
bundle into a VST3 scan location on D: configured in your DAW, if it
supports custom VST3 paths. JUCE's licensing terms apply to distribution of these binaries;
review them alongside the upstream Apache/model terms before distributing.

## 2. Verify host and transport first

The echo mode needs only Python 3.12 — no GPU packages or models. In a
separate PowerShell window:

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model echo
```

Start with **48 kHz** to verify the direct model-rate path, then repeat at
44.1 and 96 kHz. Start the standalone
or add the VST3 as a stereo effect accepting MIDI, then open the editor
and click Connect. Feed a quiet test input signal to confirm stereo audio
returns; avoid microphone-to-speaker feedback (use headphones or a DAW
test signal). The returned signal is buffered and volume-scaled, not a
bit-exact wall-clock passthrough. Monitor frame time and underruns.

The worker binds only loopback, but has no authentication, encryption,
or multi-client isolation. Use it only as a local developer test service;
do not expose it to a network. A single session is supported. A second
instance cannot independently stream until the first disconnects.

## 3. Create the CUDA Python environment

```powershell
.\windows\scripts\setup-worker.ps1
```

This clones the fork at the pinned revision and installs PyTorch 2.8.0
from the CUDA 12.8 wheel index and its minimal supporting Python packages.
It deliberately does not install the inherited JAX, TFLite, MLX or Linux-only
CLI stack. The script verifies CUDA visibility. The PyTorch 2.8.0 + CUDA 12.8 stack has been used for functional Windows
MRT2/MRT3 streaming tests and RTX 4060 benchmarks.

## 4. Download weights separately

Review the model cards and applicable terms. Run these commands only for
the models you want. Use locally trusted checkpoints/torchscript files;
do not substitute arbitrary pickle or remote Python code.

```powershell
. .\windows\scripts\use-storage.ps1
# MRT2: Google raw combined checkpoints, not .mlxfn or Transformers weights.
& $Py -c "from huggingface_hub import hf_hub_download; hf_hub_download('google/magenta-realtime-2', 'checkpoints/mrt2_small.safetensors', local_dir=r'$Assets')"
& $Py -c "from huggingface_hub import hf_hub_download; hf_hub_download('google/magenta-realtime-2', 'checkpoints/mrt2_base.safetensors', local_dir=r'$Assets')"
# MRT3: fork's converted model and combined codec.
& $Py -c "from huggingface_hub import hf_hub_download; [hf_hub_download('magenta-community/magenta-realtime-3', f, local_dir=r'$MRT3') for f in ['mrt3_base.safetensors','spectrostream.safetensors']]"
# MusicCoCa: TorchScript resources used for text prompts by either model.
& $Py -c "from huggingface_hub import hf_hub_download; [hf_hub_download('magenta-torch/magenta-rt-musiccoca-torch', f, local_dir=r'$Style') for f in ['text_encoder.pt','quantizer.pt','spm.model']]"
```

These paths follow the pinned fork's actual loader and download code.
MRT2 Small/Base and MRT3 checkpoints have been loaded on the test PC;
review model access terms and verify checkpoint integrity separately.
The MRT2 Small example below pins a revision and checksum. A blank prompt
works without MusicCoCa.

## 5. Model sessions

Close the echo worker and disconnect the plugin. Start ONE of these:

```powershell
& $Py .\windows\worker.py --model mrt2_small --assets-root $Assets --musiccoca-dir $Style
# or
& $Py .\windows\worker.py --model mrt2_base --assets-root $Assets --musiccoca-dir $Style
# or
& $Py .\windows\worker.py --model mrt3 --model-dir $MRT3 --musiccoca-dir $Style
# If graph capture fails, an explicit eager run is also available:
& $Py .\windows\worker.py --model mrt3 --model-dir $MRT3 --musiccoca-dir $Style --eager
```

Wait for the listening message before clicking Connect. Enable MIDI
conditioning for MRT2; MRT3 responds to audio input and style rather than
the MRT2 MIDI notes. Change models by stopping/restarting the worker.
Both applications use the same processor. The first release target is a
stereo VST3 effect that accepts MIDI, not a separate VST3 instrument.

## GPU smoke test: MRT2 Small first

Run these commands from the repository root after `setup-worker.ps1` succeeds.
The official MRT2 Small raw checkpoint is about 1.13 GB. Its model repository
and SHA-256 are pinned below. Review the model card and license before use.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py -c "import sys; from huggingface_hub import hf_hub_download; hf_hub_download('google/magenta-realtime-2', 'checkpoints/mrt2_small.safetensors', revision='010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc', local_dir=sys.argv[1])" $Assets
$Expected = "5dd1cbc7c606c512c21de0bcb04d4818bf0a3b873d7cbb9d1556d67d3b034de3"
if ((Get-FileHash (Join-Path $Assets "checkpoints\mrt2_small.safetensors") -Algorithm SHA256).Hash -ne $Expected) { throw "MRT2 Small checkpoint hash mismatch" }
& $Py .\windows\worker.py --model mrt2_small --assets-root $Assets
```

Wait for the listening message. With the standalone and VST3 **disconnected**
(the worker accepts only one session), open a second PowerShell window at
the repository root:

```powershell
py -3.12 .\windows\smoke_test.py --expect-model mrt2_small --frames 100 --warmup 10
```

The client validates all returned frame sizes, model identity, sequencing,
finite PCM and non-silence after warmup. It prints the frame latency
distribution and throughput relative to the 40 ms budget. A functional
pass does not imply real-time performance. The p95 should ideally remain
below 40 ms with headroom; the test runs as fast as possible and excludes
warm-up, so DAW rendering and sustained-session tests are still required.
It does not save or play generated audio. An optional `--prompt` requires
the worker to be started with MusicCoCa resources.

To verify the diagnostic client without a GPU/weights, run the echo worker,
then use `--expect-model echo` instead. Disconnect the test client before
using the DAW. Use `nvidia-smi` in another terminal for GPU/VRAM information.

## MRT2 performance comparison on RTX 4060

The initial Windows smoke test completed functionally: 100/100 active
output frames, mean 105.937 ms, p95 125.829 ms and 0.378x real-time.
The card reported 1923 MiB total used (including other GPU processes),
with 21–41% utilization during generation. This is a measured baseline,
not a prediction of incremental-mode performance.

Stop all workers and disconnect hosts before changing options.
Use the same seed, model, assets, prompt, 10 warm-up frames and 100 measured
frames for comparisons. The default streaming path avoids repeatedly
decoding a 16-frame left-context window and re-encoding unchanged
conditioning. On each connection it resets transformer state, sampling RNG
and codec state. Mid-stream style, MIDI, temperature and top-k are preserved.

```powershell
& $Py .\windows\worker.py --model mrt2_small --assets-root $Assets --mrt2-mode streaming
# In a separate terminal:
py -3.12 .\windows\smoke_test.py --expect-model mrt2_small --frames 100 --warmup 10
```

For the original behavior, restart the worker with `--mrt2-mode reference`.
Model identifiers in the output indicate which mode was tested. The
incremental codec can return active audio sooner than the reference
(overlap-save) decoder, so startup-frame counts may differ.

If streaming is still outside the 40 ms budget, repeat the smoke test after
restarting the worker with `--mrt2-mode streaming --profile`. The worker
prints a JSON breakdown of style, conditioning, Depthformer, streaming
codec, and PCM wall time upon client disconnect. It synchronizes CUDA at
stage boundaries, excludes the first 10 frames and intentionally adds
diagnostic overhead. Do not use profiling mode to measure normal
throughput. Use the ordinary smoke-test timings for real-time performance.

MRT2 streaming eager was verified on the RTX 4060: 100/100 active
frames, mean 95.110 ms, p95 109.706 ms, 0.421x real-time. The synchronized
profile measured 80.902 ms Depthformer, 11.467 ms codec, and 0.212 ms other
stages. No quantization or compilation changes are introduced. Reference
mode remains available for debugging.

### Experimental CUDA graph mode (MRT2)

Capture the whole functional Depthformer step with a fixed-size temporal
cache and incremental codec outside the graph. The first 42 frames (Small)
still run eagerly to fill the real cache without inserting artificial
history. The graph is captured during worker startup, not while a client is
waiting. A startup token parity test compares several greedy and seeded
stochastic steps against eager using changing input and sampling controls.
The graph uses persistent cache addresses, copied conditioning and scalar
controls, and per-codebook random values produced outside capture. No Triton
or torch.compile dependency is needed; the model precision remains BF16.

```powershell
& $Py .\windows\worker.py --model mrt2_small --assets-root $Assets --mrt2-mode graph
# in a second terminal (allow the cache to fill before measuring):
py -3.12 .\windows\smoke_test.py --expect-model mrt2_small --frames 100 --warmup 60
```

Ensure the worker displays "MRT2 CUDA graph ready" and the smoke report's
model string says "streaming CUDA graph". The worker prints counts of
eager/graph frames on disconnect. With MRT2 Small and 160 total requests,
expect 42 eager frames and 118 graph frames, with the first graph frame 43.
If startup capture or the parity check fails, the worker attempts eager
fallback and announces the reason; restart in streaming mode if the CUDA
context is no longer usable. A replay failure ends the session rather than
silently continuing from an invalid cache.

Use a separate run with `--profile` only if needed; the graph profiler
excludes the first 60 steps in MRT2 Small. For a longer fair eager-vs-graph
comparison, also set the smoke-test warm-up to 60 in streaming eager mode.
Graph mode is opt-in; capture may increase VRAM and startup time.
Confirmed on Windows / RTX 4060: the graph entered after 42 eager frames,
then completed 118 graph frames. With 60 warm-up and 100 measured frames:
mean 15.279 ms, p95 18.209 ms, p99 18.861 ms, zero over-budget frames,
2.618x real-time throughput, and 100/100 active frames. These are short,
unpaced worker measurements, not yet a DAW or sustained playback test.
The default remains the verified incremental eager path.

For a sustained real-time-clocked diagnostic (about 60 seconds after
warm-up), keep the Small graph worker running and use:

```powershell
py -3.12 .\windows\smoke_test.py --expect-model mrt2_small --frames 1500 --warmup 60 --paced
```

### MRT2 Base on an 8 GiB GPU

The upstream MRT2 constructor first moves its entropy model to the
requested device in FP32 and then casts to BF16. The 2.4B Base variant
can therefore exceed 8 GiB during initial loading. The Windows worker now
CPU-stages Base using the original checkpoint loader and moves the
already-converted BF16 model, decoder and quantizer to CUDA. Small's
original direct loading path is retained. Use `--mrt2-load cpu` to request
CPU staging for either model, and `--mrt2-load direct` to override on a
larger GPU. This reduces transient VRAM pressure but does not guarantee
that Base graph capture or real-time inference will fit. Host RAM/disk
requirements are higher; close other memory-intensive applications.

Use the same pinned official repository revision as Small; Base's raw
checkpoint is approximately 9.84 GB:

```powershell
. .\windows\scripts\use-storage.ps1
& $Py -c "import sys; from huggingface_hub import hf_hub_download; hf_hub_download('google/magenta-realtime-2', 'checkpoints/mrt2_base.safetensors', revision='010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc', local_dir=sys.argv[1])" $Assets
$Expected = "60f3e813d9da4a41a166c734a3074e6d54254c2fc14b0817bad6b8d25cddc044"
if ((Get-FileHash (Join-Path $Assets "checkpoints\mrt2_base.safetensors") -Algorithm SHA256).Hash -ne $Expected) { throw "MRT2 Base checkpoint hash mismatch" }
& $Py .\windows\worker.py --model mrt2_base --assets-root $Assets --mrt2-mode graph
# second terminal:
py -3.12 .\windows\smoke_test.py --expect-model mrt2_base --frames 100 --warmup 60
```

Stop the Small worker first, so both models do not occupy VRAM. The
worker prints PyTorch process allocated/reserved/peak memory and total
device free memory after loading, capture, and the session. If capture
fails or runs out of VRAM, retry `--mrt2-mode streaming` after restarting.
Confirmed on Windows / RTX 4060: Base CPU staging and graph capture fit,
with 4,785.6 MiB peak allocated and 2,135 MiB free device memory at
session end. After 60 warm-up frames, the 100-frame test measured
63.279 ms mean, 64.057 ms p95, 100/100 active output frames, and
0.632x real-time throughput. Base is functional but not real-time on
this GPU. Small's 1,500-frame paced test measured 17.073 ms mean,
18.249 ms p95 and zero over-budget frames.

To identify Base's bottleneck, restart the Base graph worker with
`--profile` and repeat the 100-frame smoke test with 60 warm-up frames.
Use the synchronized stage breakdown rather than the profiled total
for prioritizing optimization.

## MRT3 audio-to-audio diagnostic

MRT3 uses an incoming 48 kHz stereo audio stream. The pinned PyTorch fork
can load Google's raw MRT3 checkpoint and encoder directly without
installing JAX or downloading a third-party conversion. The loader maps
the checkpoint on CPU, then transfers the BF16 Depthformer and native
codec to CUDA. The existing `--model-dir` converted-weights option remains
supported. Stop other inference workers before starting MRT3.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py -c "import sys; from huggingface_hub import hf_hub_download; [hf_hub_download('google/magenta-realtime-3', f, revision='b4eaeb3df0d2ff37e5b48aa0a98d3c89f0c69007', local_dir=sys.argv[1]) for f in ['checkpoints/mrt3_base.safetensors','resources/spectrostream/encoder.safetensors']]" $MRT3Assets
& $Py .\windows\worker.py --model mrt3 --mrt3-checkpoint (Join-Path $MRT3Assets "checkpoints\mrt3_base.safetensors") --mrt3-encoder (Join-Path $MRT3Assets "resources\spectrostream\encoder.safetensors")
# In a separate PowerShell at the repository root after the worker listens:
py -3.12 .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

The above uses the official repository's checkpoint release revision; the
test stimulus is a low-amplitude stereo 1 kHz diagnostic tone, not music.
It checks valid response frames, non-silence and throughput, not
accompaniment quality. The worker prints memory counters and graph mode
at startup and session end. No additional dependencies are required
beyond the existing Windows worker setup. Confirmed on Windows / RTX 4060:
MRT3 raw checkpoint loading and graph capture fit in 8 GiB (4,782.7 MiB
peak process allocated, 2,013 MiB device free at session end), and all 100
measured frames were active. With 60 warm-up frames, mean 57.271 ms,
p95 61.421 ms, p99 68.119 ms, and 0.698x real-time throughput. All measured
frames exceeded the 40 ms deadline. If graph capture
fails, restart with `--eager` to isolate inference from graph capture.
Do not assume MRT2's graph performance carries over to MRT3, since the
latter also encodes live audio. The synchronized RTX 4060 profile measured
9.150 ms encoder features, 40.197 ms Depthformer, 11.776 ms decoder and
4.109 ms other engine time (65.232 ms inclusive engine total). Profiling
adds synchronization overhead compared with the 57.271 ms unprofiled
mean; prioritize model and codec optimizations rather than socket tuning.

### MRT3 stage profiling

Restart the same MRT3 worker with `--profile`, and run
`py -3.12 .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60`
in a second terminal. After 60 warm-up frames the profiler measures
input PCM, controls, SpectroStream encoder features, the Depthformer step
(including conditioning and graph replay), streaming decoder and output
PCM with CUDA synchronization. It uses the pinned engine's actual methods
and does not change the capture or model precision. The engine total is
inclusive of its three nested stage timings. The residual includes RVQ,
transfers, token conversion, embeddings, FIFO and profiler overhead; it
is not an isolated quantizer measurement. Use unprofiled smoke results
for actual throughput and stage timings to choose optimizations.
CUDA synchronization is deliberately opt-in.

### Experimental MRT3 encoder CUDA graph

The pinned encoder reprocesses the rolling 12-frame (480 ms) input
window every 40 ms. The experimental mode captures the fixed-shape
feature extractor as a second CUDA graph after warming its kernels.
The reverse-causal STFT arithmetic is unchanged; its Hann window and
gather indices are allocated once on CUDA outside capture instead of
copying the NumPy window during capture. The upstream convolutional
encoder, precision, RVQ, Depthformer, and streaming decoder are retained.
The first ten encoder calls still use the ordinary growing windows, and
the graph starts on input frame 12. No zero-padding of the rolling
history, model quantization or new packages are introduced.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-encoder-mode graph
# In a separate terminal:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Startup compares floating-point encoder features and checks exact
penultimate-frame RVQ tokens on three changing synthetic test inputs.
If parity or capture fails and CUDA is still usable, the original encoder
is retained; otherwise restart with `--mrt3-encoder-mode eager`.
The smoke test's model field must say `MRT3 (CUDA graph + encoder graph)`
for the optimized path. With 160 input frames, expect 10 eager encoder
calls and 149 encoder graph replays; the first input produces no
encoder call. VRAM use can increase due to the private graph pool.
Record the unprofiled latency and memory first; optionally repeat with
`--profile` to compare the encoder stage (previous mean 9.150 ms).
This optimization is opt-in and must be validated on Windows/CUDA.
It does not eliminate the repeated convolutional work or guarantee the
40 ms overall target. Reconnection preserves the original eager prefix.

Verified on Windows / RTX 4060: 10 eager encoder calls and 149 graph
replays out of 160 input frames, 100/100 measured output frames active.
The encoder stage fell from 9.150 to 2.752 ms (synchronized profile).
Unprofiled mean 48.557 ms, p95 50.522 ms, p99 51.755 ms, 0.824x
real-time throughput and 4,783.2 MiB peak process allocated. The
remaining profiled decoder cost was 10.556 ms, Depthformer 38.162 ms.

### Experimental MRT3 streaming decoder CUDA graph

The pinned streaming decoder already avoids re-decoding audio history.
Its state dictionary is updated with new tensor views on every call,
so directly capturing its Python method would replay stale cache
addresses. The experimental graph calls the original decoder with a
working dictionary and records copies of every updated convolution
cache and iSTFT overlap tail into persistent graph-owned buffers.
The actual first two decoder calls still run eagerly, including
lookahead and tail initialization. At transition the real cache values
are copied to the graph. Startup validates audio and every cache tensor
against the original decoder across multiple changing diagnostic
inputs and two independent state prefixes. Precision and lookahead
remain unchanged.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-encoder-mode graph --mrt3-decoder-mode graph
# In a second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Check that the model string reports `MRT3 (CUDA graph + encoder graph + decoder graph)`.
With 160 input frames, 159 generated frames, expect 2 eager decoder
calls and 157 decoder graph replays; the first encoder input does not
invoke the decoder. The encoder transition is unchanged. Both graph
optimizations are opt-in and can be enabled independently.
A startup capture/parity error falls back to the original decoder
if CUDA synchronizes; for an unusable CUDA context, restart with
`--mrt3-decoder-mode eager`. A replay failure ends the session rather
than pretending a partially changed cache is safe.
Repeat with `--profile` only after measuring normal throughput and VRAM.
This graph requires validation on actual Windows CUDA hardware; it
adds persistent cache copies and a private graph pool, so improvement
and additional VRAM use must be measured. Confirmed on the RTX 4060:
2 eager decoder frames, 157 decoder replays, 48.441 ms mean,
52.001 ms p95, 0.826x real-time throughput, and 4,799.2 MiB peak
allocated. This was functionally correct, but the mean gain versus
encoder-only was just 0.116 ms and p95 worsened. Keep the decoder graph
optional; encoder-only is the preferred comparison baseline.

### Experimental MRT3 token graphs

The input RVQ and output codebook embedding functions run between the
encoder, Depthformer, and decoder. Capture these original stateless
functions at their stable shapes using the original quantizer and
arithmetic (including embedding addition order). Startup checks exact
token and embedding output equality on changing diagnostic tensors.
The input RVQ retains the original eager prefix until the growing
encoder window reaches 12 frames; output embeddings can replay on the
first generated frame. No quantization or input history changes.
The existing A2A process is used unchanged, with token operations
temporarily scoped to each single-session process call. The profiler
also reports `input_rvq` and `output_embeddings` independently, even
when token graphs are disabled.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-encoder-mode graph --mrt3-token-mode graph
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

For a fair test omit the decoder graph flag; its previous measured
benefit was negligible. Check that the model string contains
`+ token graphs`. With 160 input frames and 159 generated frames,
expect 10 eager RVQ calls, 149 RVQ graph replays, and 159 embedding
graph replays. Repeat with `--profile` to isolate the two token stages.
The graph defaults to off and has not yet been validated on CUDA
hardware. If capture/parity fails and CUDA synchronizes, eager token
ops are retained; otherwise restart with `--mrt3-token-mode eager`.
Confirmed on the RTX 4060 (encoder + token graphs, original streaming
decoder): 10 eager and 149 graph RVQ calls, 159 embedding graph
replays, 47.635 ms mean, 48.161 ms p95, 51.169 ms p99, 0.840x real-time
throughput, and 4,791.4 MiB peak allocated.

### Experimental MRT3 codebook-specific BF16 logit projection

The pinned sampler computes 12,294 logits for every one of its 12
codebook steps, but uses only the corresponding 1,024 entries (after
six reserved tokens). Prepack each relevant BF16 kernel interval and
bias once, compute only the selected interval, and pad unused logits
to preserve the original sampler and soft-cap operation. Full
vocabulary debug outputs continue using the original head. This
reduces the projected columns per step by about 91.7%; the rest of
the transformer is unchanged and the end-to-end speedup is smaller.
The original weights are retained, so the packed intervals add
roughly 24 MiB of BF16 storage. This is not quantization, but a
different GEMM shape can change BF16 rounding. Startup checks
all selected head intervals with numerical tolerances, then compares
exact tokens from greedy and seeded stochastic calls to the
original sampler. Private generators avoid disturbing session RNG.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-encoder-mode graph --mrt3-token-mode graph --mrt3-logit-mode sliced
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Confirm the model string includes `+ sliced logits` and the worker
reports `"logit_mode": "sliced"`. The original encoder and token graph
counts are unchanged. Keep the decoder eager for comparison with the
47.635 ms baseline. Run again with `--profile` to inspect Depthformer
timing. If startup validation fails, the original full head is
retained; if CUDA becomes unusable, restart with
`--mrt3-logit-mode full`. The new mode is opt-in and requires
Windows GPU validation.

Confirmed on the RTX 4060 with encoder and token graphs: startup
projection and greedy/seeded token parity passed, 47.428 ms mean,
49.064 ms p95, 49.984 ms p99, 0.843x real-time, 4,815.5 MiB peak
allocated. Compared with token graphs alone, this improved the mean
by only 0.207 ms and p95 worsened. The synchronized profile showed
36.968 ms in the complete Depthformer and 11.585 ms in the
streaming decoder; profile timings are not ordinary throughput.

### Experimental MRT3 packed BF16 depth Q/K/V

The six depth self-attention blocks each compute Q, K, V separately
from the same normalized activation on every one of 12 autoregressive
codebook steps. Pack each block's three BF16 weight matrices together
once and use one matrix multiply instead of three. This replaces
216 projection matmuls per frame with 72 (144 fewer), without reducing
the mathematical work or changing the precision. Retain the original
weights, so the extra packed storage is about 36 MiB. This applies only
to the six depth blocks, not the much larger temporal/conditioning
attention weights. The original rotary embeddings, attention, KV
cache and sampler run unchanged. Dispatch is scoped to a single depth
step; CUDA replay uses stable packed storage, not Python caching.
Startup compares every Q/K/V projection numerically and checks exact
greedy and seeded stochastic samples before installing the optimized
method. No persistent cache or RNG changes occur during verification.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-encoder-mode graph --mrt3-token-mode graph --mrt3-logit-mode sliced --mrt3-qkv-mode fused
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Compare to the 47.428 ms mean and 49.064 ms p95 sliced-logit
baseline, using the same eager decoder. Expect the model string to
include `+ fused depth QKV` and the session report to show
`"qkv_mode": "fused"`. Repeat with `--profile` after measuring
ordinary throughput. If parity validation fails, the original
separate projections are used. If CUDA becomes unusable, restart
with `--mrt3-qkv-mode separate` (the default). This is opt-in, and
the actual Windows CUDA performance and parity have yet to be tested.

Confirmed on the RTX 4060: fused mode passed functionally, 47.253 ms
mean, 49.602 ms p95, 50.111 ms p99, 0.847x real-time and 4,851.3 MiB
peak allocated. The synchronized Depthformer profile was 36.650 ms.
Fusion gained only 0.175 ms mean versus sliced logits alone; p95
increased. Retain the BF16 modes as references rather than expecting
these small changes to reach sustained real-time.

### Native 8-bit projection feasibility benchmark

Before changing model precision, run the standalone synthetic CUDA
benchmark with the existing PyTorch 2.8 / CUDA 12.8 environment.
It does not load, convert or download model files, install packages,
or modify the worker. The RTX 4060's Ada architecture (SM 8.9) is
supported by the pinned PyTorch native FP8 operator, but throughput
at the actual two-row CFG batch size must be measured.

Stop the inference worker first, then run:

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\quant_bench.py --warmup 8 --repeats 40
```

The graph benchmarks rotate through the six depth layers (24 projection
matmuls with fused depth QKV, 144 MiB of BF16 weights) and one pair
of conditioning/temporal blocks (16 matmuls, 408 MiB of BF16
weights). This avoids repeatedly timing a single hot cached matrix.
The estimates multiply bundle timings by 12 and 10 respectively,
matching the pinned MRT3 layer/codebook counts. The tested modes are:

- BF16 reference with the original projection layouts and FFN bias.
- FP8 E4M3 tensor-wise weight and dynamic activation scaling with two
  actual rows, both unpadded and padded to 16 rows.
- FP8 prequantized inputs, only as an optimistic lower bound on
  projection latency; real autoregressive activations change.
- INT8 weight and activation inference via native `_int_mm`, padded
  to 32 rows (PyTorch 2.8 requires M > 16), with per-output weight
  scales and int32-to-BF16 dequantization. This is W8A8, **not**
  specialized INT8 weight-only GEMV.

The JSON reports graph timings, per-frame projection estimates,
synthetic numerical errors and unsupported CUDA operator cases.
These projections omit attention, normalization, activation functions,
sampling, embeddings, codec, and actual model activation dependencies.
Their estimates are useful for choosing a precision experiment but
are not guarantees of full-model latency, quality or VRAM savings.
An unavailable kernel is reported rather than substituted by an
unrelated implementation. Real weights, calibrated activation/quality
checks, and a paced audio benchmark are still required before any
quantized mode can become a real-time option.

Measured on RTX 4060: all graph modes succeeded. Native, unpadded
FP8 dynamic M=2 projected 18.107 ms versus 25.722 ms BF16 (7.615 ms
saved, 1.421x projection speedup); the temporal/conditioning group
accounted for 6.7743 ms of that projected saving. Padded FP8 lost
performance and INT8 dynamic saved only 1.159 ms overall. The
prequantized FP8 lower bound is not an inference mode.

### Experimental native FP8 MRT3 conditioning/temporal inference

Select `--mrt3-fp8-mode temporal` to convert the self/cross-attention
and FFN projection weights in the ten conditioning and ten temporal
blocks. This targets the largest measured saving while leaving the
six autoregressive depth blocks, embeddings, output head and audio
codec in their existing precisions. Alternative `temporal-ffn` converts
only the 40 FFN matrices; the default `bf16` changes nothing.

The model uses tensor-scaled E4M3 FP8 weights and dynamically scaled
two-row E4M3 activations with BF16 output via native PyTorch
`_scaled_mm`. The FP8 weight's column-major layout and scalar scales
are retained on CUDA. Q/K/V maintain separate weight scales but reuse
the quantized activation when the original attention code uses the
same input tensor; cross-attention K/V share their source activation.
The Python cache is scoped to a single temporal call and empty
outside it; CUDA graph replay uses freshly calculated activations.
The original BF16 parameter storage is replaced one matrix at a time,
rather than keeping another multi-GiB GPU copy. The model still uses
its original BF16 KV caches and biases. The in-memory model is
inference-only, not a checkpoint export; no checkpoint is changed.

Before any replacement, capture four deterministic BF16 model frames.
During conversion compare every real checkpoint matrix against its
BF16 projection (relative RMSE <= 0.12, cosine >= 0.985). After
conversion, compare temporal features and active codebook logits on
teacher-forced sequential reference histories (each frame relative
RMSE <= 0.25, cosine >= 0.95). Report independent, same-seed sample
token agreement, but do not demand identical tokens from a lossy
precision mode. Non-finite or severe numerical divergence stops
startup. These diagnostic thresholds are provisional, not evidence
of perceptual audio equivalence or long-session stability.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-fp8-mode temporal --mrt3-encoder-mode graph --mrt3-token-mode graph --mrt3-logit-mode sliced --mrt3-qkv-mode fused
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Keep the decoder eager for comparison against 47.253 ms mean and
49.602 ms p95 BF16. Send the `MRT3 FP8 startup comparison` JSON,
`MRT3 FP8 weights ready` memory counters, session report and smoke
test output. Expect 160 converted projections and approximately
2,040 MiB less selected weight storage for temporal mode (scales and
graph pools are additional); FFN-only should convert 40 projection
matrices and reduce selected weight storage by 960 MiB. Actual CUDA
usage and performance remain to be measured. If setup or graph
capture fails, the worker exits rather than using a partial conversion;
restart with `--mrt3-fp8-mode temporal-ffn` or `--mrt3-fp8-mode bf16`.
No extra packages, downloads, or files on C: are needed. Run the
normal benchmark first, then repeat with `--profile`.

Confirmed on RTX 4060 with `temporal`: 160 converted matrices,
2,606.0 MiB allocated immediately after conversion (vs 4,637.8 MiB
at model load), 2,749.1 MiB at session end (vs 4,778.8 MiB in the
optimized BF16 session). Startup peak was still 4,946.3 MiB.
Numerical checks passed: mean projection relative RMSE 0.038255,
mean temporal feature RMSE 0.036044, mean selected codebook logit
RMSE 0.010274, and 33/48 same-seed tokens matched. Output peak
changed from 0.92363667 to 0.60265726; audio equivalence is unproven.
Unprofiled 100-frame test: 39.613 ms mean, 41.293 ms p95,
43.445 ms p99, 23 missed deadlines and 1.010x throughput. This
meets the average 40 ms budget but not sustained deadline compliance.
Synchronized Depthformer timing declined from 36.650 to 29.539 ms.
The synchronized streaming decoder was still 10.745 ms mean.

### Experimental FP8 depth stack extensions

Two additional modes retain the validated temporal FP8 conversion and
extend it to the six depth layers:

- `temporal-depth-ffn`: FP8 for 12 depth FFN matrices (172 matrices
  total); depth attention remains BF16, and the separate opt-in BF16
  fused QKV implementation continues working.
- `temporal-depth`: FP8 for all 36 depth attention and FFN matrices
  (196 original matrices, 184 packed kernels total). Each depth
  block's Q/K/V weights are packed together as one FP8 GEMM with a
  common scalar weight scale; each projection is checked individually.
  Its parameter views share the packed storage. The mode automatically
  uses fused FP8 QKV instead of the BF16 fused QKV implementation.
  The output projection and FFN are also FP8. Depth norms, embeddings,
  adapter, soft-cap logits, sampling and KV caches remain unchanged.

The startup report now includes per-codebook error summaries in
addition to the existing four-frame teacher-forced comparison, and
separate temporal/depth projection counts. The whole-frame numerical
gate is unchanged; token agreement is diagnostic, not an exact
requirement. No checkpoint is modified. Both modes are experimental;
neither has undergone Windows CUDA validation yet.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-fp8-mode temporal-depth --mrt3-encoder-mode graph --mrt3-token-mode graph --mrt3-logit-mode sliced --mrt3-qkv-mode fused
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

Full mode should report `"qkv_mode": "fused-fp8"` and 196 original
matrices. If numerical validation fails, or timing/quality is worse,
try `--mrt3-fp8-mode temporal-depth-ffn` with the same other options.
Keep `temporal` as the validated baseline. Compare both ordinary
throughput and synchronized timings; the preceding synthetic
benchmark estimated only 0.841 ms of depth projection savings, so
a meaningful end-to-end improvement is not guaranteed. If a mode
meets the p95 budget and sounds acceptable, repeat a paced 1,500-frame
test to assess sustained deadline compliance:

```powershell
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 1500 --warmup 60 --paced
```

Confirmed full `temporal-depth` on RTX 4060: 196 matrices converted,
184 packed kernels; mean selected codebook logit RMSE 0.025601,
35.42% same-seed token agreement (17/48), numerical gate passed.
Session-end allocation was 2,639.3 MiB. Unprofiled mean 38.145 ms,
p95 39.549 ms, p99 41.428 ms, 3/100 deadline misses. Synchronized
Depthformer was 28.226 ms, decoder 10.612 ms. Paced 1,500-frame test:
59.999 seconds, 38.053 ms mean, 38.713 ms p95, 39.937 ms p99,
42.477 ms maximum, 15 missed round-trip deadlines (1%), 1.051x
mean throughput, and functional/p95 pass. There were 1,492 active
frames and an output peak of 2.60261297. Quality remains unverified;
this is not a zero-underrun DAW qualification. Profiling explicitly
synchronizes GPU stages and should not be used as the real-time gate.

### Experimental FP32 streaming decoder geometry optimizations

The pinned SpectroStream decoder implements transpose convolution as
zero insertion, explicit padding and ordinary cross-correlation. It
also runs shared-weight decoder groups 0 and 1 sequentially. The
additional `--mrt3-decoder-opt` choices are independent of the
existing eager/graph flag:

- `reference`: original FP32 streaming implementation (default).
- `native`: prepack the seven transpose kernels as flipped IOHW
  tensors and use native `conv_transpose2d`, cropping the full native
  output to the original causal streaming interval.
- `batch`: process the two shared-weight channel groups in one batch,
  with independent group histories and original channel ordering.
- `native-batch`: both optimizations.

Normal convolutions, activation functions, causality/overlap history,
iSTFT, codec precision and lookahead remain the original algorithms.
Before use, compare two changing 12-frame token sequences (22
non-empty audio frames) and the original logical state/cache tensors
against the reference decoder. The provisional parity limits are
relative RMSE <= 0.005 and relative maximum error <= 0.02 of the
reference peak, with a small absolute tolerance for near-zero values.
FP32 kernel ordering is not bit-exact. A parity/setup failure retains
the reference decoder if CUDA is usable; a replay failure is fatal.
The added packed transpose weights consume some memory.

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\worker.py --model mrt3 --mrt3-fp8-mode temporal-depth --mrt3-encoder-mode graph --mrt3-token-mode graph --mrt3-logit-mode sliced --mrt3-qkv-mode fused --mrt3-decoder-opt native-batch
# Second PowerShell:
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 100 --warmup 60
```

A successful startup reports `MRT3 decoder optimization parity` and
the session shows `"decoder_opt": "native-batch"`. Initially leave
`--mrt3-decoder-mode` eager to isolate the optimization. Repeat with
`--profile` for decoder-stage comparison only and without profiling
for real-time qualification. If combined mode is rejected or slower,
try `--mrt3-decoder-opt batch` or `--mrt3-decoder-opt native`
individually. If it improves normal throughput, repeat the paced
1,500-frame test; the graph mode can then be tested separately.
These options require actual CUDA performance/parity testing.

The smoke test also reports over-full-scale frame/sample counts,
inactive-frame count and longest run, consecutive round-trip deadline
misses, and paced schedule lateness against the original 25 Hz clock.
Inactive audio is not necessarily transport loss. The JUCE bridge
now preserves finite over-range float PCM through its output ring and
applies smoothed volume **before** safety clipping. Non-finite values are
replaced with silence. The host reports samples clipped after gain.
For auditioning, opt into a worker-side trim (e.g.
`--mrt3-output-trim-db -12`); this attenuates without hard clipping
before the host and preserves the default raw level for benchmarks.
It is not a limiter or a guarantee that every future sample is below
full scale. No audio files are created by these diagnostics.

## MRT3 native-batch validation and host qualification

RTX 4060 8 GiB, PyTorch 2.8.0+cu128, FP8 temporal-depth, encoder/token
graphs, sliced logits and fused depth QKV:

| Measurement | Reference decoder | Native-batch decoder |
|---|---:|---:|
| Unprofiled mean (100 frames) | 38.145 ms | 36.105 ms |
| Unprofiled p95 | 39.549 ms | 38.696 ms |
| Deadline misses (>40 ms) | 3 | 0 |
| Profiled streaming decoder mean | 10.612 ms | 5.313 ms |
| Process allocated after session | 2639.3 MiB | 2682.0 MiB |

Native-batch passed the 22-frame FP32 decoder/cache numerical parity
test (max audio relative RMSE 0.00410). The combined FP8 path remains
approximate; numerical checks do not establish perceptual equivalence.
Both unpaced runs had 92 active measured frames out of 100. See the sustained decoder comparison below; live host testing remains outstanding. Profiled timings are diagnostic, not the acceptance clock.

First run the native-batch command above without profiling; in another
activated PowerShell:

```powershell
. .\windows\scripts\use-storage.ps1
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 1500 --warmup 60 --paced
```

Then restart the worker with the identical flags plus
`--mrt3-decoder-mode graph` and repeat. Confirm both the requested
`decoder_opt` and actual `decoder_mode` in the session report; a setup
fallback is not a successful graph comparison. Select eager if graph
mode fails or does not improve pacing/memory. Compare deadline misses,
longest miss streak, schedule lateness, inactive audio and raw peak.
Keep the real-time host disconnected while testing.

The JUCE host supports a one- or two-frame output prebuffer (default
two). Change it before connecting; restoring a different buffer setting
disconnects an active session. Two frames reserve 80 ms of PCM before
starting, versus 40 ms for one. Re-prime fades audio in; it does not make
a model consistently slower than real time usable.
Metrics include latest/max request time, requests over 40 ms, queue
occupancy, underruns, dropped input samples, raw peak and post-volume
clipped samples. Counters reset on host audio preparation, not each
connection. The callback retains its no-lock/no-allocation architecture.

After the build passes, test echo first (section 2), then MRT2 Small
and the winning MRT3 configuration. Keep the audio device at 48 kHz,
leave the prebuffer at two, use a quiet input and low output volume,
and observe counters during a multi-minute session. Try one frame
only after two frames is stable. Use `--mrt3-output-trim-db -12` for
initial MRT3 audition if desired; leave trim at zero for speed/peak
comparisons. A VST3 test requires a DAW that can scan a D: location.
The native-batch worker remains unchanged by the host implementation.
Validate live Windows audio, including actual host latency and jitter,
before treating the following nominal latency report as exact.

## Host sample rates, automation and latency

The worker protocol stays fixed at 48 kHz stereo, 25 inference frames/s.
The host accepts integer rates divisible by 25 between 16 and 192 kHz,
including 44.1, 48, 88.2, 96, 176.4 and 192 kHz. No rate change is required
in the Python worker. Each request consumes 40 ms of host audio, runs
the two-channel band-limited SpeexDSP converter (quality 7), processes
one model frame, and converts the returned audio back to the host rate.
At 48 kHz both filters are bypassed. Resampling work and allocations
are confined to host preparation or the inference thread. The ring
capacity scales with the device rate while retaining the original SPSC
algorithm. Gain smoothing retains its 10 ms constant at every rate.

A successful connection starts nominal playout after one additional
40 ms frame beyond the selected prebuffer: 80 ms with one frame, 120 ms
with two, plus SRC filter delay. The processor reports this value
in host samples via JUCE setLatencySamples for DAW compensation, and
shows the host rate, nominal latency and any startup lateness. If the
server has not produced enough audio by then or there is an underrun,
the host waits/re-primes; this is NOT sample-accurate compensation
for model lookahead, actual execution jitter, or post-underrun drift.
Measure end-to-end with an echo impulse before relying on PDC in a mix.
Counters accumulate until device re-prepare, except startup lateness
which resets on a new connection. Disconnect can cancel a pending socket
transfer, even if the user immediately reconnects. A server still
computing a frame may take time before it can accept the new session.

Temperature, Top K, MRT2 MIDI conditioning and input style capture, Volume,
MRT3 Audio CFG, role, shared input gate and gate threshold have stable
JUCE VST3 parameter IDs, editor attachments, and audio-block atomic
snapshots. Existing saved state remains readable. Prompt changes are
committed by Apply or Enter rather than embedding every keystroke;
prompt embedding may still stall a live MRT2 session. The output
prebuffer and text prompt are not automatable. The GUI now supports
managed worker selection as well as the external worker. Only one live
client per worker is supported; MIDI event timing is still frame-level,
not host sample accurate.

Offline/faster-than-real-time render is explicitly unsupported: the
processor disconnects and outputs silence if the DAW marks processing
non-real-time. Capture/record in real time instead. Live VST3 host
automation and PDC must be tested in the actual DAW.

## MRT2 gate and input-reference style capture

MRT2 Small and Base are **style/MIDI-conditioned music generators**, not
the frame-to-frame audio-to-audio model used by MRT3. Previously the
host's audio frames only clocked MRT2 generation. This caused seemingly
unrelated, autonomous music even when the input was silent.

- **Input gate** is shared by MRT2 and MRT3 and defaults on at -60 dBFS.
  In MRT2, an above-threshold stereo RMS input OR a MIDI onset/sustain
  (when MRT2 MIDI conditioning is enabled) opens it. After 200 ms without
  either, the worker fades and returns silence. The model still advances
  its internal state, including the CUDA graph warmup; this is output
  gating, not an MRT2 force-silence token feature. Disable the gate for
  intentional prompt-only/free-running generation.
- Audio-triggered generation with no captured reference still does NOT
  condition the output on the audio content. Use **MRT2 capture input
  style (10 s, replaces prompt)** for that. Supply a continuous reference
  you are permitted to use. The worker waits for signal, collects ten
  seconds of contiguous audio in RAM (at least one second above the
  threshold), converts it to 16 kHz mono using a low-pass FIR, and uses
  the pinned MusicCoCa audio tower to produce twelve style tokens.
  The style reference replaces the text prompt and does not replace
  MIDI conditioning. It is a one-shot musical style embedding, not
  note-by-note transcription or low-latency audio-to-audio transformation.
- Output is muted while capturing or encoding, even if the input gate
  is disabled. Status shows progress, ready, or missing assets/failure.
  The CPU embedding runs on one background thread while GPU generation
  continues silently. It can still contend for CPU/RAM. Capture and
  tokens are session-local, and are never saved to disk; toggle the
  capture checkbox off then on (or reconnect) to recapture. An in-flight
  CPU job may finish before the next capture is embedded, but its old
  result cannot affect a newer session. Manual Ctrl+C during CPU
  embedding may wait for that job to finish; a managed worker can be stopped.
- Neither the worker nor the host automatically downloads the audio
  tower. In addition to the existing text resources, the pinned fork's
  local loader expects these two files. If absent, acquire them from the
  same trusted MusicCoCa repository, subject to its terms (availability
  must be verified by the download; no alternative provider is assumed):

```powershell
. .\windows\scripts\use-storage.ps1
& $Py -c "from huggingface_hub import hf_hub_download; [hf_hub_download('magenta-torch/magenta-rt-musiccoca-torch', f, local_dir=r'$Style') for f in ['text_encoder.pt','quantizer.pt','spm.model','music_encoder.pt','mel_params.npz']]"
```

The optional protocol extension is
`"mrt2":{"silence_gate":true,"gate_db":-60,"input_style":false}`.
Legacy manual clients and benchmarks that omit it retain free-running
generation. New hosts send both model-specific objects; the worker
uses only its own model's controls. Echo ignores both objects.
The original parameter IDs for the shared gate are preserved for
saved VST3 sessions. Audio-reference capture is experimental: the
pinned loader's interface and CPU/RAM-only orchestration are tested
with synthetic input and mock embedding, but acoustic quality and
live GPU timing require validation on Windows hardware.

## MRT3 input conditioning and silence

The FP8 reference-codec profile is **not** an input passthrough or
full-precision reference model. MRT3 encodes incoming PCM and uses the
Depthformer to generate new audio tokens conditioned on that input.
The reference codec decodes these generated tokens using the unmodified
streaming decoder. FP8 still approximates model weights/activations.
Even greedy generation can sound different from the input.

- First confirm the **Input peak** indicator responds to your source,
  even before connecting. JUCE standalone may initially mute input to
  prevent feedback. Select the correct audio input and, with headphones
  or isolated monitoring, unmute the input using JUCE's warning/setting.
  Verify routing with Echo before starting MRT3. In a DAW, route input
  to the effect and enable monitoring as appropriate.
- **MRT3 audio CFG** controls the learned audio-conditioning token
  (0.0 to 2.0 in 0.1 steps); host default 1.2 is an experimental
  input-following starting point, not an audio similarity guarantee.
  Try decreasing Temperature to 0 for greedy sampling. Clear the style
  prompt and Apply to isolate audio conditioning.
- **MRT3 role** optionally conditions generation toward bass, drums,
  other instruments or combinations; Any leaves role unconditioned.
- **Input gate** defaults on in the host, with a -60 dBFS
  threshold. It measures post-SRC, stereo 40 ms RMS, not the UI's
  peak meter. After 200 ms below threshold it requests silence tokens
  and mutes the returned audio (5 ms transition ramp). The model and
  codec state still advance. Disable the gate for autonomous generation
  or adjust its threshold for quiet input. Gate defaults and audio CFG
  apply to older saved host states too.
- The optional MRT1 metadata object is
  `"mrt3":{"audio_cfg":1.2,"role":-1,"silence_gate":true,"gate_db":-60}`.
  Role -1 is unconditioned; 0..6 follow the pinned fork ROLE_NAMES order.
  Older manual clients and smoke tests that omit this object keep
  upstream audio CFG 0.6 and no gate. Echo always ignores the gate.
  Rebuild the host and update the worker together. An older external
  worker ignores the extension, including the input gate.

The input peak meter is a decaying pre-output peak indication, not
a gate-state display. Live input conditioning/mute transitions require
listening and timing tests on the GPU and actual audio devices.

## Sustained MRT3 decoder comparison

RTX 4060, 60 warm-up + 1500 paced measured frames, FP8 temporal-depth:

| Mode actually used | Mean | p95 | p99 | >40 ms | Longest misses | Maximum schedule lateness |
|---|---:|---:|---:|---:|---:|---:|
| Reference decoder (earlier run) | 38.053 | 38.713 | 39.937 | 15 | not measured | not measured |
| Native-batch eager, run A | 37.534 | 41.704 | 43.357 | 230 | 46 | 157.137 ms |
| Native-batch eager, run B | 37.192 | 39.926 | 42.624 | 75 | 50 | 128.427 ms |

The second native-batch run requested decoder CUDA graph capture, but
the cache parity check rejected it (three of 30,720 elements outside
the original tolerance); it actually used eager throughout. Do not
interpret run B as a CUDA graph speedup or relax the graph gate to
force acceptance. Both native-batch runs generated 1559 frames from
1560 inputs, had eight inactive measured frames and 267 samples over
full scale (peak about 2.602). The earlier reference decoder has the
better sustained tail behavior, so it is the provisional FP8 live
preset. Native-batch remains an explicit experimental choice.
Multiple repeated / longer runs are required before making it default.

For optional timing diagnosis, add a new D: CSV path to the paced
smoke command. It records frame number, round-trip time, start and
completion lateness, peak and activity; no PCM or per-frame disk
writes. It refuses to overwrite an existing file.

```powershell
. .\windows\scripts\use-storage.ps1
$Timeline = Join-Path $MrtDataRoot ("mrt3-timing-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".csv")
& $Py .\windows\smoke_test.py --expect-model mrt3 --frames 7500 --warmup 60 --paced --timeline $Timeline
```

## Managed worker in standalone and VST3

The editor has a model/worker selector, Start/Stop Worker, Connect,
and a Copy Log Path action. External/manual mode remains the default
and continues to use localhost:48329. Managed selection is session-only;
opening a saved DAW project never launches Python automatically.

1. Launch the built standalone EXE or DAW normally. The host reads
   `windows/mrt-storage.ini` and uses the compiled-in checkout and local
   venv; no shell activation is required for managed workers. Use the
   **Edit storage INI** button to change the D: data location; restart
   the host after changing it.
2. Stop manual CUDA workers before loading another model on an 8 GiB GPU.
3. Choose managed Echo for the first audio test. Click Start Worker and
   wait for Ready, then Connect. No GPU packages are needed for Echo, but
   the D: venv must exist (setup-worker.ps1 creates it).
4. Disconnect/Stop Worker, choose MRT2 Small, MRT2 Base or MRT3, and repeat.
   MRT2 Base and MRT3 BF16 are functional but not real-time on the tested
   RTX 4060. FP8 is explicitly approximate. The managed MRT3 presets
   use the reference decoder by default; the experimental native-batch
   preset remains separate. MRT3 managed presets attenuate the worker
   output by 12 dB for initial listening. Manual benchmarks remain raw.
5. Click Stop Worker to release the owned GPU process, or close the
   processor/host; merely closing a VST editor does not stop its worker.

Every managed worker uses a unique OS-selected loopback port, publishes
a readiness JSON marker after model setup/listen, and sends stdout/stderr
to `$env:MRT_DATA_ROOT\worker-logs\worker-*.log`. Python is launched
directly, without a command shell, with its D: working directory and
storage environment. The marker is matched to a live process in the
owned Windows Job, including a potential Python venv redirector child.
The job is killed on stop or host termination. A Windows session-wide
lease prevents a second managed worker from competing for GPU memory.
It does not automatically stop external/manual workers. Only explicit
user action launches a worker. In a DAW that prohibits child job
assignment, switch back to External and start Python separately.

Managed workers are still local unauthenticated TCP services; ephemeral
ports avoid collisions but are not authentication. Only one managed
worker is allowed per Windows session and only one active client per
worker; this is not production multi-instance GPU scheduling. The host
requires a separate Connect after readiness; model startup need not be
real-time. Startup failure / exit is visible in the editor and the log
is retained on D:. No automatic restart or model download is attempted.

## Tests

Portable core with no JUCE, Python inference or GPU dependency (pinned SpeexDSP source is fetched):

```powershell
. .\windows\scripts\use-storage.ps1
cmake -S windows -B windows/build-core -DMRT_BUILD_HOST=OFF
cmake --build windows/build-core --config Release
ctest --test-dir windows/build-core -C Release --output-on-failure
& $Py -m unittest discover -s windows/tests -v
```

The GPU-free Python managed-worker test exercises an OS-selected port,
readiness marker, echo exchange and timeline metrics. Windows CI also
opts into a D:-only test venv and checks native managed-job launch,
ownership lease, socket echo and stop when the checkout is on D:. The
CI lifecycle test clears the inherited activation variables before launching
the host, verifies the INI and D: path checks and confirms child environment
isolation. The default local CTest run never starts a worker automatically.
The Windows host test also instantiates the JUCE processor without an
audio device or worker, checks reported latency and parameter-state
round trips, and confirms disconnected/offline processing is silent.
C++ tests cover exact 40 ms rate conversion across standard rates, 48 kHz
bypass, stereo history reset, rejection of an above-Nyquist test signal,
variable-size callback blocks, connection cancellation and rapid reconnect,
two-frame priming, gain-before-clipping, non-finite sanitation,
SPSC wrap/ordering under concurrency, original MIDI
onset/release latching, unsupported sample rate, worker connect/disconnect,
in-place stereo output, and basic input/output handling. Python tests cover
echo, fragmented TCP reads, malformed metadata, and truncated frames.
The C++ portable tests and Python protocol tests passed on Linux, and
GitHub Actions MSVC builds (Standalone and VST3) and core/host tests passed.
The latest INI-based managed-worker lifecycle check remains under validation;
consult the [Windows workflow status](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/actions/workflows/windows-port.yml) before relying on direct launch.
Windows CUDA inference (MRT2 Small/Base and MRT3), sustained MRT2
Small and a prior paced FP8 MRT3 configuration are validated on the RTX 4060.
The native-batch decoder passes the short timing test, but sustained
RTX 4060 measurements showed bursty deadline misses. Actual Windows DAW
loading, real-time Base and end-to-end audio latency remain to be validated.

## Remaining steps toward full function

1. Maintain the successful MSVC build; validate INI-based direct launch,
   WASAPI/ASIO support and VST3 host scanning.
2. Extend the existing RTX 4060 MRT2 Small/Base and MRT3 benchmarks to longer
   sessions and additional hardware. Optimize MRT2 Base and MRT3's sustained
   deadline behavior, track VRAM and startup cost, and validate acoustic quality.
3. Verify the implemented rate conversion, nominal PDC and live automation
   across Windows devices and DAWs. Add sample-accurate transport behavior,
   measured/model-specific latency and deadline-aligned underrun recovery.
4. Validate supervised worker selection and cleanup in real Windows
   hosts. Replace unauthenticated loopback transport with authenticated
   per-session transport, add automatic recovery and a proper
   multi-instance/GPU sharing policy.
5. Validate MRT2 audio-reference capture and add remaining conditioning
   (live style audio, style/role CFG, mirror/other MRT3 controls), MIDI timing, a dedicated instrument target if
   needed, model/resource management and installers. Existing upstream examples
   and UI are not yet feature-equivalent.
6. Run long GPU stress tests, DAW compatibility checks and licensing review
   before calling this a production release.
