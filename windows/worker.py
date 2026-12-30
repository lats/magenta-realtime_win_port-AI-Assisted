# SPDX-License-Identifier: Apache-2.0
"""Local, single-session inference worker; never imported into the DAW."""
import argparse
import gc
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

HOST, PORT = "127.0.0.1", 48329
FRAME_SAMPLES = 1920
FRAME_BYTES = FRAME_SAMPLES * 2 * 4
MAX_META = 65536
SOCKET_POLL_INTERVAL = 0.25  # Bound blocking Winsock calls so Ctrl+C can be handled.
SESSION_IDLE_TIMEOUT = 15.0
TORCH_COMMIT = "a67c9901523efaeb0b7fae3943547e0e809c0341"


def recv_exact(sock, size, allow_eof=False, *, idle_timeout=None):
    buf = bytearray()
    deadline = None if idle_timeout is None else time.monotonic() + idle_timeout
    while len(buf) < size:
        try:
            data = sock.recv(size - len(buf))
        except socket.timeout:
            if deadline is None or time.monotonic() >= deadline:
                raise
            continue
        if not data:
            if allow_eof and not buf:
                return None
            raise EOFError("Truncated frame")
        buf.extend(data)
        if idle_timeout is not None:
            deadline = time.monotonic() + idle_timeout
    return bytes(buf)


def mrt3_controls(meta):
    """Optional MRT1 extension. Old clients retain the original defaults."""
    ext = meta.get("mrt3", {})
    if not isinstance(ext, dict):
        raise ValueError("Invalid mrt3 controls")
    cfg = ext.get("audio_cfg", 0.6)
    role = ext.get("role", -1)
    gate = ext.get("silence_gate", False)
    gate_db = ext.get("gate_db", -60.0)
    if type(cfg) not in (float, int) or not math.isfinite(cfg) or not 0 <= cfg <= 2:
        raise ValueError("Invalid mrt3 audio_cfg")
    if type(role) is not int or not -1 <= role <= 6:
        raise ValueError("Invalid mrt3 role")
    if type(gate) is not bool:
        raise ValueError("Invalid mrt3 silence_gate")
    if type(gate_db) not in (float, int) or not math.isfinite(gate_db) or not -90 <= gate_db <= -30:
        raise ValueError("Invalid mrt3 gate_db")
    return float(cfg), None if role == -1 else role, gate, float(gate_db)


def mrt2_controls(meta):
    """Optional host extension; legacy/manual inference stays free-running."""
    ext = meta.get("mrt2", {})
    if not isinstance(ext, dict):
        raise ValueError("Invalid mrt2 controls")
    gate = ext.get("silence_gate", False)
    gate_db = ext.get("gate_db", -60.0)
    reference = ext.get("input_style", False)
    if type(gate) is not bool or type(reference) is not bool:
        raise ValueError("Invalid mrt2 silence_gate or input_style")
    if type(gate_db) not in (float, int) or not math.isfinite(gate_db) or not -90 <= gate_db <= -30:
        raise ValueError("Invalid mrt2 gate_db")
    return gate, float(gate_db), reference


class InputGate:
    """40 ms input RMS gate with 200 ms hold and session-local state."""
    def __init__(self):
        self.remaining = 0
        self.was_open = None

    def update(self, enabled, rms, threshold_db, midi_active=False):
        if not enabled:
            self.remaining = 0
            opened = True
        elif midi_active or rms >= 10.0 ** (threshold_db / 20.0):
            self.remaining = 5
            opened = True
        elif self.remaining > 0:
            self.remaining -= 1
            opened = True
        else:
            opened = False
        previous = self.was_open
        self.was_open = opened
        return opened, previous


def validate(meta):
    if not isinstance(meta, dict):
        raise ValueError("Expected metadata object")
    seq = meta.get("seq")
    if type(seq) is not int or not 0 <= seq <= 0x7fffffff:
        raise ValueError("Invalid sequence")
    prompt = meta.get("prompt")
    if not isinstance(prompt, str) or len(prompt.encode("utf-8")) > 4096:
        raise ValueError("Invalid prompt")
    temperature = meta.get("temperature")
    if type(temperature) not in (float, int) or not math.isfinite(temperature) or not 0 <= temperature <= 3:
        raise ValueError("Invalid temperature")
    top_k = meta.get("top_k")
    if type(top_k) is not int or not 1 <= top_k <= 1024:
        raise ValueError("Invalid top_k")
    notes = meta.get("notes")
    if not isinstance(notes, list) or len(notes) != 128 or any(
        type(n) is not int or n not in (-1, 0, 1, 2) for n in notes
    ):
        raise ValueError("Invalid MIDI notes")
    mrt3_controls(meta)
    mrt2_controls(meta)


def read_request(sock):
    header = recv_exact(sock, 8, allow_eof=True, idle_timeout=SESSION_IDLE_TIMEOUT)
    if header is None:
        return None
    magic, length = struct.unpack("<4sI", header)
    if magic != b"MRT1" or not 0 < length <= MAX_META:
        raise ValueError("Invalid request header")
    meta = json.loads(recv_exact(sock, length, idle_timeout=SESSION_IDLE_TIMEOUT).decode("utf-8"))
    pcm = recv_exact(sock, FRAME_BYTES, idle_timeout=SESSION_IDLE_TIMEOUT)
    return meta, pcm


def reply(sock, meta, pcm=b""):
    payload = json.dumps(meta, ensure_ascii=True, allow_nan=False).encode("utf-8")
    if not 0 < len(payload) <= MAX_META:
        raise ValueError("Invalid response metadata length")
    # Retain the session idle timeout across short, interruptible socket waits.
    remaining = memoryview(struct.pack("<4sI", b"MRO1", len(payload)) + payload + pcm)
    deadline = time.monotonic() + SESSION_IDLE_TIMEOUT
    while remaining:
        try:
            sent = sock.send(remaining)
        except socket.timeout:
            if time.monotonic() >= deadline:
                raise
            continue
        if sent == 0:
            raise EOFError("Connection closed during response")
        remaining = remaining[sent:]
        deadline = time.monotonic() + SESSION_IDLE_TIMEOUT


class Echo:
    name = "echo"

    def reset(self):
        pass

    def process(self, meta, pcm):
        return pcm


class TorchAdapter:
    def __init__(self, args):
        repo = args.torch_repo.resolve()
        if not (repo / "magenta_rt" / "torch").is_dir():
            raise FileNotFoundError(f"Missing pinned PyTorch fork: {repo}")
        revision = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != TORCH_COMMIT:
            raise RuntimeError(f"Expected PyTorch fork {TORCH_COMMIT}, got {revision}")
        sys.path.insert(0, str(repo))
        import numpy as np
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; install CUDA-enabled PyTorch and an NVIDIA driver.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This development backend requires CUDA bfloat16 support.")
        self.np = np
        self.torch = torch
        self.args = args
        self.style_model = None
        self.prompt = None
        self.tokens = None
        print(f"CUDA: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}", flush=True)

    def report_cuda_memory(self, phase):
        from model_loading import cuda_memory_report
        try:
            print(json.dumps(cuda_memory_report(self.torch, phase), indent=2), flush=True)
        except Exception as exc:
            print(f"CUDA memory counters unavailable: {exc}", flush=True)

    def style(self, prompt):
        if prompt != self.prompt:
            if not prompt:
                tokens = None
            else:
                if self.style_model is None:
                    from magenta_rt.torch.musiccoca import MusicCoCa
                    require_files(self.args.musiccoca_dir, ["text_encoder.pt", "quantizer.pt", "spm.model"])
                    self.style_model = MusicCoCa(resource_dir=str(self.args.musiccoca_dir), device="cpu")
                tokens = self.style_model.embed_tokens(prompt)
            self.prompt, self.tokens = prompt, tokens
        return self.tokens

    def encode(self, audio):
        audio = self.np.asarray(audio, dtype=self.np.dtype("<f4"))
        if audio.shape == (0, 2):
            audio = self.np.zeros((FRAME_SAMPLES, 2), dtype="<f4")
        if audio.shape != (FRAME_SAMPLES, 2):
            raise RuntimeError(f"Unexpected model output shape {audio.shape}")
        return self.np.nan_to_num(audio, nan=0, posinf=0, neginf=0).astype("<f4", copy=False).tobytes()


def require_files(root, filenames):
    if root is None:
        raise ValueError(f"Provide a local model/resource directory containing {', '.join(filenames)}.")
    for filename in filenames:
        if not (root / filename).is_file():
            raise FileNotFoundError(root / filename)


class MRT2(TorchAdapter):
    def __init__(self, args):
        super().__init__(args)
        from magenta_rt import paths
        from magenta_rt.torch import MagentaRT2
        from magenta_rt.torch.system import make_sampler, _float_to_int16
        from mrt2_stream import MRT2Stream

        if args.assets_root is None:
            raise ValueError("MRT2 requires --assets-root.")
        require_files(args.assets_root / "checkpoints", [args.model + ".safetensors"])
        paths.set_magenta_home(args.assets_root)
        from model_loading import load_mrt2
        strategy = args.mrt2_load
        if strategy == "auto":
            strategy = "cpu" if args.model == "mrt2_base" else "direct"
        print(f"Loading {args.model} with {strategy} BF16 loading...", flush=True)
        self.model = load_mrt2(MagentaRT2, self.torch, args.model, strategy)
        self.report_cuda_memory("MRT2 model loaded")
        self.float_to_int16 = _float_to_int16
        self.stream = None
        self.state = None
        if args.mrt2_mode != "reference":
            depth_graph = None
            if args.mrt2_mode == "graph":
                from mrt2_graph import MRT2DepthGraph
                print("Capturing MRT2 Depthformer CUDA graph and checking token parity...", flush=True)
                try:
                    with self.torch.no_grad():
                        depth_graph = MRT2DepthGraph(self.model, self.torch, make_sampler)
                except Exception as exc:
                    print(f"MRT2 CUDA graph unavailable: {exc}", flush=True)
                    print("Trying the incremental eager fallback.", flush=True)
                if depth_graph is None:
                    # A failed capture can leave CUDA unusable. Only fall back
                    # if the device still synchronizes; otherwise restart.
                    try:
                        gc.collect()
                        self.torch.cuda.synchronize()
                        self.torch.cuda.empty_cache()
                    except Exception as exc:
                        raise RuntimeError("CUDA capture failed; restart worker with --mrt2-mode streaming") from exc
                else:
                    print(f"MRT2 CUDA graph ready; graph replay after {depth_graph.keep} eager frames.", flush=True)
            self.stream = MRT2Stream(self.model, self.torch, make_sampler, args.seed, args.profile,
                                     depth_graph=depth_graph)
            if depth_graph is not None:
                self.name = args.model + " (streaming CUDA graph)"
            elif args.mrt2_mode == "graph":
                self.name = args.model + " (streaming eager fallback)"
            else:
                self.name = args.model + " (streaming eager)"
        else:
            self.name = args.model + " (eager reference)"
        from mrt2_reference import InputStyleCapture
        self.reference = InputStyleCapture(self.np, self.check_reference_resources,
                                           self.embed_reference)
        self.report_cuda_memory("MRT2 ready")

    def check_reference_resources(self):
        require_files(self.args.musiccoca_dir, ["text_encoder.pt", "quantizer.pt", "spm.model",
                                               "music_encoder.pt", "mel_params.npz"])

    def embed_reference(self, mono_16k):
        # Deliberately separate from the live text encoder, and CPU-only.
        # Local resource_dir prevents the pinned fork from downloading anything.
        from magenta_rt.torch.musiccoca import MusicCoCa
        self.check_reference_resources()
        model = MusicCoCa(resource_dir=str(self.args.musiccoca_dir), device="cpu")
        return model.tokenize(model.embed_audio(mono_16k, 16000)).tolist()

    def reset(self):
        self.state = None
        self.input_gate = InputGate()
        self.output_was_open = None
        self.reference.reset()
        self.status = ""
        if self.stream is not None:
            self.stream.reset()

    def report_session(self):
        if self.stream is not None:
            self.stream.report()
        self.report_cuda_memory("MRT2 session ended")

    def process(self, meta, pcm):
        gate, gate_db, reference = mrt2_controls(meta)
        frame = None
        rms = 0.0
        if gate or reference:
            frame = self.np.frombuffer(pcm, dtype="<f4").reshape(FRAME_SAMPLES, 2)
            frame = self.np.clip(self.np.nan_to_num(frame, nan=0, posinf=0, neginf=0), -1, 1)
            rms = float(self.np.sqrt(self.np.mean(frame * frame)))
        midi_active = gate and any(note in (1, 2) for note in meta["notes"])
        opened, _ = self.input_gate.update(gate, rms, gate_db, midi_active)
        tokens, status = self.reference.update(reference, frame, rms, gate_db)
        # Reference mode replaces the prompt; never play unconditioned audio
        # while waiting for the capture/embedding, even with the gate disabled.
        opened = opened and (not reference or tokens is not None)
        self.status = ("MRT2: " + status if reference else
                       "MRT2: input/MIDI gate closed" if gate and not opened else "")
        if reference and tokens is not None and not opened:
            self.status += " (gate closed)"
        previous = self.output_was_open
        self.output_was_open = opened

        def style():
            return tokens if reference else self.style(meta["prompt"])

        def gate_output(encoded):
            if not opened and not previous:
                return bytes(FRAME_BYTES)
            if (opened and previous is False) or (not opened and previous):
                wav = self.np.frombuffer(encoded, dtype="<f4").reshape(FRAME_SAMPLES, 2).copy()
                start, end = (0, 1) if opened else (1, 0)
                wav[:240] *= self.np.linspace(start, end, 240, dtype=self.np.float32)[:, None]
                if not opened:
                    wav[240:] = 0
                return wav.tobytes()
            return encoded

        # Continue advancing history/codec and graph warmup while muted.
        # Unlike MRT3, MRT2 has no graph-safe force-silence token control.
        with self.torch.no_grad():
            if self.stream is None:
                audio, self.state = self.model.generate(
                    style=style(), notes=meta["notes"], frames=1, seed=self.args.seed,
                    temperature=meta["temperature"], top_k=meta["top_k"], state=self.state,
                )
                return gate_output(self.encode(audio))

            style_tokens = self.stream.stage("style", style)
            audio = self.stream.frame(style_tokens, meta["notes"], meta["temperature"], meta["top_k"])

            def encode_pcm():
                wav = audio[0].float().cpu().numpy()
                # Match upstream generate()'s gain, rounding and PCM scaling.
                i16 = self.float_to_int16(wav)
                return gate_output(self.encode(i16.astype(self.np.float32) / 32768.0))

            result = self.stream.stage("pcm", encode_pcm)
            self.stream.finish_frame()
            return result


class MRT3(TorchAdapter):
    def __init__(self, args):
        super().__init__(args)
        from magenta_rt.torch.mrt3_engine import A2AEngine, load_models

        from model_loading import load_mrt3
        models = load_mrt3(load_models, self.torch, args.model_dir,
                           args.mrt3_checkpoint, args.mrt3_encoder)
        self.report_cuda_memory("MRT3 model loaded")
        self.fp8 = None
        if args.mrt3_fp8_mode != "bf16":
            from magenta_rt.torch.mrt3 import build_conditioning
            from mrt3_fp8 import MRT3FP8
            print(f"Preparing experimental MRT3 FP8 mode {args.mrt3_fp8_mode} and checking actual checkpoint projections...", flush=True)
            try:
                self.fp8 = MRT3FP8(self.torch, models[0], build_conditioning, args.mrt3_fp8_mode)
            except Exception as exc:
                raise RuntimeError("MRT3 FP8 setup failed; restart with a narrower mode "
                                   "(temporal-depth-ffn, temporal, temporal-ffn, or bf16). "
                                   "No checkpoint was modified.") from exc
            gc.collect()
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
            self.report_cuda_memory("MRT3 FP8 weights ready")
        self.qkv_fusion = None
        self.fp8_depth_qkv = self.fp8 is not None and self.fp8.depth_qkv_fused
        if self.fp8_depth_qkv:
            print("MRT3 full FP8 depth mode uses its own fused FP8 Q/K/V projections.", flush=True)
        elif args.mrt3_qkv_mode == "fused":
            from mrt3_qkv import MRT3FusedQKV
            print("Preparing MRT3 fused BF16 depth Q/K/V projections and checking token parity...", flush=True)
            try:
                self.qkv_fusion = MRT3FusedQKV(models[0], self.torch)
            except Exception as exc:
                print(f"MRT3 fused depth QKV unavailable: {exc}. Using original projections.", flush=True)
            if self.qkv_fusion is not None:
                self.qkv_fusion.install()
                print("MRT3 fused depth QKV ready; startup greedy and seeded token parity passed.", flush=True)
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("MRT3 QKV setup failed; restart with --mrt3-qkv-mode separate") from exc
        self.logit_slice = None
        if args.mrt3_logit_mode == "sliced":
            from mrt3_logit_slice import MRT3LogitSlice
            print("Preparing MRT3 codebook-specific BF16 logit projection and checking token parity...", flush=True)
            try:
                self.logit_slice = MRT3LogitSlice(models[0], self.torch)
            except Exception as exc:
                print(f"MRT3 sliced logits unavailable: {exc}. Using original full projection.", flush=True)
            if self.logit_slice is not None:
                self.logit_slice.install()
                print("MRT3 sliced logits ready; startup greedy and seeded token parity passed.", flush=True)
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("MRT3 projection setup failed; restart with --mrt3-logit-mode full") from exc
        with self.torch.no_grad():
            self.engine = A2AEngine(*models, use_graph=not args.eager)
            try:
                self.engine.capture()
                if self.engine.graph is None and not args.eager:
                    raise RuntimeError("No MRT3 CUDA graph was captured")
                self.name = "MRT3 (eager)" if args.eager else "MRT3 (CUDA graph)"
            except Exception as exc:
                if args.eager:
                    raise
                if self.fp8 is not None:
                    raise RuntimeError("MRT3 FP8 CUDA graph capture failed; restart with "
                                       "--mrt3-fp8-mode bf16 or use --eager for diagnostics") from exc
                print(f"CUDA graph warm-up failed: {exc}. Trying eager mode.", flush=True)
                self.engine = None
            if self.engine is None:
                gc.collect()
                self.torch.cuda.empty_cache()
                self.engine = A2AEngine(*models, use_graph=False)
                self.engine.capture()
                self.name = "MRT3 (eager fallback)"
        if self.fp8 is not None:
            self.name = self.name.removesuffix(")") + f" + FP8 {self.fp8.mode})"
        if self.fp8_depth_qkv:
            self.name = self.name.removesuffix(")") + " + fused FP8 depth QKV)"
        elif self.qkv_fusion is not None:
            self.name = self.name.removesuffix(")") + " + fused depth QKV)"
        if self.logit_slice is not None:
            self.name = self.name.removesuffix(")") + " + sliced logits)"
        self.encoder_graph = None
        if args.mrt3_encoder_mode == "graph" and self.engine.graph is not None:
            from magenta_rt.torch import spectrostream_encoder
            from magenta_rt.torch.mrt3_engine import ENCODER_WINDOW
            from mrt3_encoder_graph import MRT3EncoderGraph, EncoderGraphDispatch
            print("Capturing fixed-window MRT3 encoder graph and checking feature/RVQ parity...", flush=True)
            try:
                graph = MRT3EncoderGraph(self.engine, self.torch, spectrostream_encoder,
                                         FRAME_SAMPLES, ENCODER_WINDOW)
                self.encoder_graph = EncoderGraphDispatch(self.engine.enc.forward_features, graph)
            except Exception as exc:
                print(f"MRT3 encoder graph unavailable: {exc}. Trying original encoder.", flush=True)
            if self.encoder_graph is not None:
                self.engine.enc.forward_features = self.encoder_graph
                self.name = self.name.removesuffix(")") + " + encoder graph)"
                print("MRT3 encoder graph ready; replay begins with the full 12-frame input window.", flush=True)
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("CUDA capture failed; restart with --mrt3-encoder-mode eager") from exc
        self.decoder_opt = None
        if args.mrt3_decoder_opt != "reference":
            from magenta_rt.torch import spectrostream
            from mrt3_decoder_opt import MRT3DecoderOpt
            print(f"Preparing MRT3 decoder optimization {args.mrt3_decoder_opt} and checking FP32 audio/cache parity...", flush=True)
            try:
                self.decoder_opt = MRT3DecoderOpt(self.engine, self.torch, spectrostream,
                                                   args.mrt3_decoder_opt, FRAME_SAMPLES)
            except Exception as exc:
                print(f"MRT3 decoder optimization unavailable: {exc}. Using reference decoder.", flush=True)
            if self.decoder_opt is not None:
                self.decoder_opt.install()
                self.name = self.name.removesuffix(")") + f" + decoder {self.decoder_opt.mode})"
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("MRT3 decoder setup failed; restart with --mrt3-decoder-opt reference") from exc
        self.output_scale = 10.0 ** (args.mrt3_output_trim_db / 20.0)
        if args.mrt3_output_trim_db:
            print(f"MRT3 output trim: {args.mrt3_output_trim_db:g} dB (before host clipping)", flush=True)
        self.decoder_graph = None
        if args.mrt3_decoder_mode == "graph" and self.engine.graph is not None:
            from magenta_rt.torch.spectrostream import codes_to_embeddings
            from mrt3_decoder_graph import MRT3DecoderGraph, DecoderGraphDispatch
            print("Capturing stateful MRT3 decoder graph and checking audio/cache parity...", flush=True)
            try:
                decoder_graph = MRT3DecoderGraph(self.engine, self.torch, codes_to_embeddings, FRAME_SAMPLES)
                self.decoder_graph = DecoderGraphDispatch(self.engine.dec.decode_streaming, decoder_graph)
            except Exception as exc:
                print(f"MRT3 decoder graph unavailable: {exc}. Trying eager streaming decoder.", flush=True)
            if self.decoder_graph is not None:
                self.engine.dec.decode_streaming = self.decoder_graph
                self.name = self.name.removesuffix(")") + " + decoder graph)"
                print("MRT3 decoder graph ready; replay begins after the two real eager decoder calls.", flush=True)
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("CUDA capture failed; restart with --mrt3-decoder-mode eager") from exc
        token_graphs = None
        if args.mrt3_token_mode == "graph" and self.engine.graph is not None:
            from magenta_rt.torch import mrt3_engine
            from mrt3_token_graphs import MRT3TokenGraphs
            print("Capturing MRT3 input RVQ and output token embedding graphs...", flush=True)
            try:
                token_graphs = MRT3TokenGraphs(self.engine, self.torch, mrt3_engine,
                                               FRAME_SAMPLES, mrt3_engine.ENCODER_WINDOW)
            except Exception as exc:
                print(f"MRT3 token graphs unavailable: {exc}. Trying original token operations.", flush=True)
            if token_graphs is not None:
                self.name = self.name.removesuffix(")") + " + token graphs)"
                print("MRT3 token graphs ready; exact token/embedding parity passed.", flush=True)
            else:
                try:
                    gc.collect()
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception as exc:
                    raise RuntimeError("CUDA capture failed; restart with --mrt3-token-mode eager") from exc
        self.profile = None
        if args.profile:
            from mrt3_profile import MRT3Profile
            self.profile = MRT3Profile(self.engine, self.torch.cuda.synchronize, include_token_ops=True)
        self.token_ops = None
        if token_graphs is not None or self.profile is not None:
            from magenta_rt.torch import mrt3_engine
            from mrt3_token_graphs import TokenOps
            self.token_ops = TokenOps(self.engine, mrt3_engine, token_graphs, self.profile)
            self.engine.process = self.token_ops.process
        self.reset()
        self.report_cuda_memory("MRT3 ready")

    def report_session(self):
        print(json.dumps({
            "mode": self.name,
            "input_frames": self.engine.frames_in,
            "generated_frames": self.engine.frames_generated,
            "logit_mode": "sliced" if self.logit_slice is not None else "full",
            "qkv_mode": ("fused-fp8" if self.fp8_depth_qkv else
                         "fused" if self.qkv_fusion is not None else "separate"),
            "fp8_mode": self.fp8.mode if self.fp8 is not None else "bf16",
            "encoder_mode": "CUDA graph" if self.encoder_graph else "eager",
            "encoder_eager_frames": (self.encoder_graph.eager_frames if self.encoder_graph
                                     else self.engine.frames_generated),
            "encoder_graph_frames": self.encoder_graph.graph_frames if self.encoder_graph else 0,
            "decoder_mode": "CUDA graph" if self.decoder_graph else "eager",
            "decoder_opt": self.decoder_opt.mode if self.decoder_opt is not None else "reference",
            "output_trim_db": self.args.mrt3_output_trim_db,
            "decoder_eager_frames": (self.decoder_graph.eager_frames if self.decoder_graph
                                     else self.engine.frames_generated),
            "decoder_graph_frames": self.decoder_graph.graph_frames if self.decoder_graph else 0,
            "token_mode": "CUDA graph" if self.token_ops and self.token_ops.graphs else "eager",
            **(self.token_ops.report() if self.token_ops else {
                "rvq_eager_frames": self.engine.frames_generated, "rvq_graph_frames": 0,
                "embedding_eager_frames": self.engine.frames_generated, "embedding_graph_frames": 0,
            }),
        }, indent=2), flush=True)
        if self.profile and self.profile.frames > self.profile.warmup:
            print(json.dumps(self.profile.report(), indent=2), flush=True)
        self.report_cuda_memory("MRT3 session ended")

    def reset(self):
        self.engine.reset()
        self.engine.set_controls(seed=self.args.seed)
        self.last_controls = None
        self.input_gate = InputGate()
        if self.encoder_graph:
            self.encoder_graph.reset()
        if self.decoder_graph:
            self.decoder_graph.reset()
        if self.token_ops:
            self.token_ops.reset()
        if self.profile:
            self.profile.reset()

    def stage(self, name, fn):
        return self.profile.call(name, fn) if self.profile else fn()

    def process(self, meta, pcm):
        def input_pcm():
            frame = self.np.frombuffer(pcm, dtype="<f4").reshape(FRAME_SAMPLES, 2).copy()
            return self.np.clip(self.np.nan_to_num(frame, nan=0, posinf=0, neginf=0), -1, 1)

        frame = self.stage("input_pcm", input_pcm)
        cfg, role, gate, gate_db = mrt3_controls(meta)
        # Both channels contribute independently: anti-phase stereo is not silence.
        rms = float(self.np.sqrt(self.np.mean(frame * frame))) if gate else 0.0
        opened, previous = self.input_gate.update(gate, rms, gate_db)

        def controls():
            settings = (meta["prompt"], meta["temperature"], meta["top_k"], cfg, role, not opened)
            if settings != self.last_controls:
                self.engine.set_controls(style=self.style(settings[0]), temperature=settings[1],
                                         top_k=settings[2], cfg_audio=cfg, role=role,
                                         force_silence=not opened)
                self.last_controls = settings

        with self.torch.no_grad():
            self.stage("controls", controls)
            # Always advance the encoder, token history and decoder, even when gated.
            audio = self.stage("engine_total", lambda: self.engine.process(frame))

        def output_pcm():
            if audio.shape == (FRAME_SAMPLES, 2):
                # Forced-silence tokens can still decode residual audio. Mute the
                # returned frame as well. Ramp only at transitions (5 ms).
                if not opened:
                    if previous:
                        faded = self.np.zeros_like(audio)
                        faded[:240] = audio[:240] * self.np.linspace(1, 0, 240, dtype=self.np.float32)[:, None]
                        return self.encode(faded * self.output_scale)
                    return self.encode(self.np.zeros_like(audio))
                if previous is False:
                    audio_out = audio.copy()
                    audio_out[:240] *= self.np.linspace(0, 1, 240, dtype=self.np.float32)[:, None]
                    return self.encode(audio_out * self.output_scale)
            return self.encode(audio if self.output_scale == 1.0 else audio * self.output_scale)

        result = self.stage("output_pcm", output_pcm)
        if self.profile:
            self.profile.finish_frame()
        return result


def serve_connection(sock, backend):
    backend.reset()
    sock.settimeout(SOCKET_POLL_INTERVAL)
    while True:
        request = read_request(sock)
        if request is None:
            return
        meta, pcm = request
        seq = meta.get("seq", -1) if isinstance(meta, dict) else -1
        try:
            validate(meta)
            audio = backend.process(meta, pcm)
            if len(audio) != FRAME_BYTES:
                raise ValueError("Wrong output frame length")
        except Exception as exc:
            # Do not continue a potentially partially-advanced model session.
            reply(sock, {"seq": seq if type(seq) is int else -1,
                         "ok": False, "error": str(exc)[:4096]})
            raise
        response = {"seq": seq, "ok": True, "model": backend.name}
        if getattr(backend, "status", ""):
            response["status"] = backend.status
        reply(sock, response, audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("echo", "mrt2_small", "mrt2_base", "mrt3"), default="echo")
    parser.add_argument("--port", type=int, default=PORT,
                        help="Loopback port; 0 asks the OS to select an unused port")
    parser.add_argument("--ready-file", type=Path,
                        help="Write new JSON readiness marker after listening (managed host)")
    parser.add_argument("--torch-repo", type=Path, default=Path(__file__).parent / ".deps" / "torch")
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Directory containing converted MRT3 weights")
    parser.add_argument("--mrt3-checkpoint", type=Path, help="Official MRT3 raw checkpoint safetensors")
    parser.add_argument("--mrt3-encoder", type=Path, help="Official MRT3 SpectroStream encoder safetensors")
    parser.add_argument("--musiccoca-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eager", action="store_true", help="Disable MRT3 CUDA graph capture")
    parser.add_argument("--mrt3-encoder-mode", choices=("eager", "graph"), default="eager",
                        help="Original MRT3 encoder (default) or experimental fixed-window CUDA graph")
    parser.add_argument("--mrt3-decoder-opt", choices=("reference", "native", "batch", "native-batch"),
                        default="reference", help="Optional FP32 native transpose/batched stereo decoder")
    parser.add_argument("--mrt3-output-trim-db", type=float, default=0.0,
                        help="Optional output attenuation in dB, from -60 to 0 (before host clipping)")
    parser.add_argument("--mrt3-decoder-mode", choices=("eager", "graph"), default="eager",
                        help="Original MRT3 decoder (default) or experimental stateful CUDA graph")
    parser.add_argument("--mrt3-token-mode", choices=("eager", "graph"), default="eager",
                        help="Original token ops or experimental exact RVQ/embedding CUDA graphs")
    parser.add_argument("--mrt3-fp8-mode",
                        choices=("bf16", "temporal", "temporal-ffn", "temporal-depth-ffn", "temporal-depth"),
                        default="bf16", help="Experimental FP8 temporal and optional depth projections; "
                        "temporal-depth includes fused FP8 depth QKV")
    parser.add_argument("--mrt3-qkv-mode", choices=("separate", "fused"), default="separate",
                        help="Original depth Q/K/V projections or experimental packed BF16 depth QKV")
    parser.add_argument("--mrt3-logit-mode", choices=("full", "sliced"), default="full",
                        help="Original vocabulary projection or experimental codebook-specific BF16 projection")
    parser.add_argument("--mrt2-load", choices=("auto", "cpu", "direct"), default="auto",
                        help="Auto CPU-stages Base before BF16 CUDA transfer; Small loads directly")
    parser.add_argument("--mrt2-mode", choices=("streaming", "reference", "graph"), default="streaming",
                        help="Streaming eager (default), experimental CUDA graph, or original generate() reference")
    parser.add_argument("--profile", action="store_true",
                        help="Print synchronized MRT2 streaming or MRT3 stage timings at session end")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.ready_file is not None and args.port != 0:
        parser.error("--ready-file requires --port 0 for an isolated managed worker")
    if not math.isfinite(args.mrt3_output_trim_db) or not -60 <= args.mrt3_output_trim_db <= 0:
        parser.error("--mrt3-output-trim-db must be finite and between -60 and 0")
    if (args.mrt3_decoder_opt != "reference" or args.mrt3_output_trim_db != 0) and args.model != "mrt3":
        parser.error("MRT3 decoder optimization/output trim require --model mrt3")
    if args.mrt3_fp8_mode != "bf16" and args.model != "mrt3":
        parser.error("--mrt3-fp8-mode requires --model mrt3")
    if args.mrt3_qkv_mode == "fused" and args.model != "mrt3":
        parser.error("--mrt3-qkv-mode fused requires --model mrt3")
    if args.mrt3_logit_mode == "sliced" and args.model != "mrt3":
        parser.error("--mrt3-logit-mode sliced requires --model mrt3")
    if "graph" in (args.mrt3_encoder_mode, args.mrt3_decoder_mode, args.mrt3_token_mode) and (args.model != "mrt3" or args.eager):
        parser.error("MRT3 encoder/decoder/token graph modes require --model mrt3 without --eager")
    if os.name == "nt" and (args.model != "echo" or args.ready_file is not None):
        # Protect direct worker launches too, not only the PowerShell setup.
        from storage import configure_storage, d_path
        try:
            root, _ = configure_storage()
            if args.ready_file is not None:
                args.ready_file = d_path(args.ready_file)
                session_dir = d_path(root / "worker-logs")
                if args.ready_file.parent != session_dir or args.ready_file.suffix != ".json":
                    raise ValueError("Managed readiness file must be a JSON file inside D: worker-logs")
            if args.model.startswith("mrt2_") and args.assets_root is None:
                args.assets_root = root / "assets"
            if args.model == "mrt3" and all(
                path is None for path in (args.model_dir, args.mrt3_checkpoint, args.mrt3_encoder)
            ):
                args.mrt3_checkpoint = root / "mrt3" / "checkpoints" / "mrt3_base.safetensors"
                args.mrt3_encoder = root / "mrt3" / "resources" / "spectrostream" / "encoder.safetensors"
            if args.musiccoca_dir is None:
                args.musiccoca_dir = root / "musiccoca"
            for attr in ("torch_repo", "assets_root", "model_dir", "mrt3_checkpoint",
                         "mrt3_encoder", "musiccoca_dir"):
                value = getattr(args, attr)
                if value is not None:
                    setattr(args, attr, d_path(value))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.mrt3_checkpoint is not None or args.mrt3_encoder is not None:
        if args.model != "mrt3" or args.model_dir is not None or args.mrt3_checkpoint is None or args.mrt3_encoder is None:
            parser.error("--mrt3-checkpoint and --mrt3-encoder must be used together with --model mrt3, without --model-dir")
    if args.profile and (args.model == "echo" or (args.model.startswith("mrt2_") and args.mrt2_mode == "reference")):
        parser.error("--profile requires MRT2 streaming/graph or MRT3 mode")
    backend = Echo() if args.model == "echo" else MRT3(args) if args.model == "mrt3" else MRT2(args)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((HOST, args.port))
            listener.listen(1)
            listener.settimeout(SOCKET_POLL_INTERVAL)
            actual_port = listener.getsockname()[1]
            print(f"{backend.name}: listening on {HOST}:{actual_port} (one client at a time)", flush=True)
            if args.ready_file is not None:
                # Exclusive creation: the host assigns a unique path and verifies PID.
                # A reader seeing a partially written JSON document retries on its next poll.
                with args.ready_file.open("x", encoding="utf-8") as marker:
                    json.dump({"pid": os.getpid(), "port": actual_port,
                               "model": args.model, "actual_model": backend.name}, marker)
                    marker.flush()
            while True:
                try:
                    conn, addr = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    print(f"Client connected: {addr}", flush=True)
                    try:
                        serve_connection(conn, backend)
                    except (EOFError, OSError, ValueError, RuntimeError) as exc:
                        print(f"Session ended: {exc}", flush=True)
                    finally:
                        report = getattr(backend, "report_session", None)
                        if report is not None:
                            report()
                    print("Client disconnected.", flush=True)
    finally:
        if isinstance(backend, MRT2):
            if backend.reference.future is not None and not backend.reference.future.done():
                print("Waiting for the CPU reference encoder to finish...", flush=True)
            backend.reference.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nWorker stopped.", flush=True)
