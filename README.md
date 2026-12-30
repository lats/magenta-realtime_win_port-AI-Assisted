# Magenta RealTime — Windows Port (AI-Assisted)

[![Windows port build](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/actions/workflows/windows-port.yml/badge.svg?branch=windows-juce-port)](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/actions/workflows/windows-port.yml)

**An unofficial, AI-assisted Windows port of Google's [Magenta RealTime](https://github.com/magenta/magenta-realtime), targeting NVIDIA GPUs and native Windows audio applications.**

This community fork aims to bring Magenta RealTime 2 (MRT2) and Magenta RealTime 3 (MRT3) to Windows as a standalone application and VST3 effect, retaining portable algorithms and real-time design concepts from the upstream C++ engine while replacing the Apple-specific host and inference layers.

The port is developed with AI assistance, with human direction, hardware testing and iterative performance measurements. It is **not an official Google or Magenta release**, and is not yet a production-ready replacement for the upstream macOS applications. AI-assisted changes and experimental optimizations require review and real-world testing.

> [!IMPORTANT]
> Windows development is on the [**windows-juce-port**](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/tree/windows-juce-port) branch. The default main branch retains the original upstream codebase and serves as the project landing page; it does not contain the Windows implementation. Use the development branch for Windows builds.

## What this fork changes

| Upstream | Windows port |
| --- | --- |
| Apple-specific application and AUv3 hosting | JUCE 8 native Windows x64 standalone and VST3 effect with MIDI input |
| MLX / Apple Silicon inference engine | [PyTorch fork](https://github.com/multimodalart/magenta-realtime-torch), NVIDIA CUDA inference in a separate Python worker |
| Native Apple audio facilities | JUCE device/DAW integration and SpeexDSP stereo sample-rate conversion |
| Real-time streaming concepts | Portable C++ SPSC ring buffer, MIDI onset tracking and asynchronous inference retained |
| Model/resource storage | Configurable local INI; project storage deliberately restricted to D: during this development phase |

The native host exchanges fixed 40 ms stereo audio frames (48 kHz) with a local inference process over TCP loopback. Network operations, resampling and inference run outside the real-time audio callback. CUDA graphs and incremental streaming are used to reduce inference overhead; selected MRT3 modes also use experimental FP8 weight and activation quantization.

## Model support and measured performance

- **MRT2 Small** (230M parameters): style- and MIDI-conditioned generation; the recommended first model for real-time testing.
- **MRT2 Base** (2.4B parameters): functionally working in the CUDA worker, but not real-time on the tested RTX 4060.
- **MRT3 Base** (2.3B parameters): audio-conditioned accompaniment generation; BF16 is functional, and FP8 is an approximate experimental path for approaching real-time on the 8 GB test GPU.

These are measured **worker round-trip frame times**, not end-to-end DAW/audio-device latency. Hardware: RTX 4060 8 GB, 32 GB system RAM target, PyTorch 2.8.0 + CUDA 12.8. Frame deadline: 40 ms.

| Configuration | Test | Mean | p95 | Frames over 40 ms | Status |
| --- | --- | ---: | ---: | ---: | --- |
| MRT2 Small, streaming CUDA graph | 1,500 paced frames | 17.073 ms | 18.249 ms | 0 | Sustained worker test passed |
| MRT2 Base, streaming CUDA graph | 100 unpaced frames | 63.279 ms | 64.057 ms | 100 | Functional; misses real-time budget |
| MRT3 BF16, fused depth QKV + graphs | 100 unpaced frames | 47.253 ms | 49.602 ms | 100 | Functional; misses real-time budget |
| MRT3 FP8 temporal-depth, reference streaming decoder | 1,500 paced frames | 38.053 ms | 38.713 ms | 15 | Near real-time; limited headroom |
| MRT3 FP8 temporal-depth, native-batch decoder | 1,500 paced frames | 37.534 ms | 41.704 ms | 230 | Experimental; bursty deadline misses |

FP8 changes numerical behavior and generated tokens. Startup numerical checks do **not** establish equivalent acoustic quality, and passing a p95 timing gate does not establish glitch-free playback. These results are from one development PC; there is no general GPU compatibility or performance guarantee. For configurations, raw benchmarks and test interpretation, see the [Windows development guide](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/blob/windows-juce-port/windows/README.md).

## Current implementation status

- Standalone and VST3 targets compile under MSVC; the host and portable C++ tests have passed.
- MRT2 and MRT3 CUDA workers have completed functional streaming tests on Windows.
- Native managed-worker launch, cleanup and echo transport have been implemented. The new INI-based direct-launch lifecycle is still being validated in Windows CI.
- Input gating, MIDI and style prompts, stream diagnostics, nominal latency reporting and experimental MRT2 input-style capture are implemented; live device/DAW behavior still needs validation.
- MRT3 generates new accompaniment conditioned on the input, not an exact audio passthrough. MRT2 is a style/MIDI-conditioned generator, not a frame-by-frame audio transformation model.
- Offline DAW rendering, production multi-instance scheduling, measured end-to-end latency, broad ASIO/WASAPI and DAW compatibility, and a self-contained installer are not yet supported or validated.

## Build on Windows

### Requirements

- Windows 10/11 x64 and an NVIDIA RTX 40-series GPU (RTX 4060 8 GB is the test hardware).
- NVIDIA driver compatible with CUDA 12.8, 32 GB system RAM recommended for development.
- Visual Studio 2022 with Desktop development with C++, MSVC v143 and Windows SDK.
- CMake 3.27+, Git and Python 3.12 x64.
- A D: drive with sufficient space for the checkout, dependencies, caches and model checkpoints.

From PowerShell:

~~~powershell
Set-Location D:\
git clone --branch windows-juce-port https://github.com/lats/magenta-realtime_win_port-AI-Assisted.git
Set-Location .\magenta-realtime_win_port-AI-Assisted
.\windows\scripts\setup-worker.ps1
.\windows\scripts\build.ps1
~~~

Download model checkpoints and optional MusicCoCa resources separately according to the [Windows development guide](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/blob/windows-juce-port/windows/README.md#4-download-weights-separately). Start with the Echo worker before testing a CUDA model.

### Outputs

~~~text
windows/build/MRTWindows_artefacts/Release/Standalone/
windows/build/MRTWindows_artefacts/Release/VST3/
~~~

The standalone executable and VST3 bundle use the built checkout's local Python virtual environment. The INI-based launch path is designed to work without a preactivated PowerShell environment. A moved checkout needs a rebuild; the binaries are not a self-contained distribution. Copy the full VST3 bundle to a D: plugin scan directory supported by your DAW.

### Configurable storage

Edit the locally generated, untracked **windows/mrt-storage.ini** (also accessible via **Edit storage INI** in the application):

~~~ini
[storage]
data_root = D:\MagentaRTWindows
~~~

The default is a MagentaRTWindows directory beside the checkout. Model data, project caches, logs, temporary data and standalone settings are routed underneath this root. Restart the application and workers after changing it. Existing files are not automatically moved. This is a D:-only project storage policy, not a guarantee that Windows, GPU drivers or the DAW never write their own files elsewhere.

## Project structure

- [windows/](https://github.com/lats/magenta-realtime_win_port-AI-Assisted/tree/windows-juce-port/windows) — Windows host, worker, scripts, tests and development guide.
- [core/](core/) — upstream C++ engine and portable algorithms.
- [magenta_rt/](magenta_rt/) — original JAX/MLX Python library.
- [examples/](examples/) — upstream sample apps (including Apple targets).
- [docs/](docs/) — original upstream documentation.

The upstream root CMake build and Apple targets remain separate; Windows-specific builds use windows/CMakeLists.txt.

## Upstream acknowledgements and resources

Credit goes to the original Magenta RealTime authors and contributors, and the maintainers of the PyTorch port. This fork adapts their work for Windows; it does not claim authorship or ownership of the original models.

- [Official Magenta RealTime repository and original README](https://github.com/magenta/magenta-realtime)
- [Official MRT2](https://magenta.withgoogle.com/mrt2) and [MRT3](https://magenta.withgoogle.com/mrt3) apps and project information
- [Upstream documentation](https://magenta.github.io/magenta-realtime/)
- [MRT2 model weights/card](https://huggingface.co/google/magenta-realtime-2) and [MRT3 model weights/card](https://huggingface.co/google/magenta-realtime-3)
- [PyTorch implementation](https://github.com/multimodalart/magenta-realtime-torch)
- [JUCE](https://github.com/juce-framework/JUCE) and [SpeexDSP](https://github.com/xiph/speexdsp)

## License

Original and contributed project code is licensed under [Apache 2.0](LICENSE). The upstream model weights are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode); review their model cards and usage terms ([MRT2](MODEL-MRT2.md#terms-of-use), [MRT3](MODEL-MRT3.md#terms-of-use)). JUCE, SpeexDSP, PyTorch and other dependencies carry separate licensing terms; review these before any redistribution.

## Citing the original work

Please cite the original Magenta RealTime authors' [technical report](https://arxiv.org/abs/2508.04651).

**BibTeX:**

```
@inproceedings{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    booktitle={NeurIPS Creative AI},
    year={2025}
}
```
