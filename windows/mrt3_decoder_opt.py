# SPDX-License-Identifier: Apache-2.0
"""Optional FP32 SpectroStream streaming decoder geometry optimizations.

Use the pinned decoder's state/activation/iSTFT implementations, but
replace explicit zero insertion with native transpose convolution and/or
batch the two channel groups that use identical decoder weights.
"""
from contextlib import ExitStack
import json
import math

from mrt3_logit_slice import temporary_method

MODES = ("reference", "native", "batch", "native-batch")
MAX_RELATIVE_RMSE = 0.005
MAX_RELATIVE_PEAK_ERROR = 0.02
ABS_ERROR_FLOOR = 2e-6


def transpose_crop(kernel, stride, before, total_input, new_input):
    """Full conv-transpose output interval for zero-dilate/pad/correlate.

    Correlation with left padding L is full convolution with spatially
    reversed weights, cropped at k-1-L. The original streaming code emits
    only the last new_input * stride entries of its causal result.
    """
    start = kernel - 1 - before + (total_input - new_input) * stride
    stop = start + new_input * stride
    full = (total_input - 1) * stride + kernel
    if not (0 <= start <= stop <= full):
        raise ValueError("Unsupported SpectroStream transpose convolution crop")
    return start, stop


def batch_state_to_reference(torch, state):
    """Unbatch the two shared-weight group histories for parity comparisons."""
    expanded = {}
    for name, value in state.items():
        if name.startswith("gb/"):
            if not torch.is_tensor(value) or value.shape[0] % 2:
                raise ValueError("Invalid batched SpectroStream state")
            groups = value.chunk(2, dim=0)
            for i, group in enumerate(groups):
                expanded[f"g{i}/{name[3:]}"] = group
        else:
            expanded[name] = value
    return expanded


def compare_tensor(torch, expected, actual, label):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise RuntimeError(f"Decoder {label} shape or dtype mismatch")
    if not expected.numel():
        return 0.0, 0.0
    a, b = expected.float(), actual.float()
    if not bool(torch.isfinite(a).all().item()) or not bool(torch.isfinite(b).all().item()):
        raise RuntimeError(f"Non-finite decoder {label}")
    diff = (a - b).abs()
    rms = float(diff.square().mean().sqrt().item())
    ref_rms = float(a.square().mean().sqrt().item())
    peak_error = float(diff.amax().item())
    ref_peak = float(a.abs().amax().item())
    relative_rmse = rms / max(ref_rms, 1e-12)
    relative_peak = peak_error / max(ref_peak, 1e-12)
    if (not math.isfinite(relative_rmse) or not math.isfinite(relative_peak)
            or (rms > ABS_ERROR_FLOOR and relative_rmse > MAX_RELATIVE_RMSE)
            or peak_error > ABS_ERROR_FLOOR + MAX_RELATIVE_PEAK_ERROR * ref_peak):
        raise RuntimeError(f"Decoder {label} parity failed: relative RMSE {relative_rmse:.6f}, "
                           f"relative peak error {relative_peak:.6f}")
    return relative_rmse, relative_peak


class MRT3DecoderOpt:
    def __init__(self, engine, torch, spectrostream, mode, frame_samples):
        if mode not in MODES[1:]:
            raise ValueError("Unknown experimental decoder optimization")
        self.engine, self.torch, self.ss = engine, torch, spectrostream
        self.decoder, self.mode = engine.dec, mode
        self.native = mode in ("native", "native-batch")
        self.batch = mode in ("batch", "native-batch")
        self.original_decode = self.decoder.decode_streaming
        self.frame_samples = frame_samples
        self.weights = {}
        if spectrostream.CHANNEL_SPLITS != 2 or len(spectrostream.RATIOS) != 7:
            raise ValueError("Unexpected pinned SpectroStream architecture")
        with torch.no_grad():
            if self.native:
                self.pack_weights()
            self.report = self.verify()

    def pack_weights(self):
        # HWIO cross-correlation kernel -> flipped IOHW native transpose
        # convolution kernel. Retain original FP32 weights for reference.
        for key, w in self.decoder.w.items():
            path = key.replace("__", "/")
            if "/conv2dtranspose_" not in path or not path.endswith("/conv/kernel"):
                continue
            if w.ndim != 4 or w.dtype != self.torch.float32:
                raise ValueError("Unexpected SpectroStream transpose kernel")
            prefix = path[:-len("/conv/kernel")]
            self.weights[prefix] = w.permute(2, 3, 0, 1).flip((-1, -2)).contiguous()
        if len(self.weights) != len(self.ss.RATIOS):
            raise ValueError(f"Expected seven packed transpose kernels, got {len(self.weights)}")

    def native_transpose(self, x, prefix, kh, kw, strides, st, key):
        sh, sw = strides
        pt = self.ss._transpose_pad(kh, sh, "causal")
        pf = self.ss._transpose_pad(kw, sw, "same")
        ctx = (pt[0] + sh - 1) // sh + 1
        history = st.get(key)
        if history is None:
            history = x.new_zeros(x.shape[0], x.shape[1], ctx, x.shape[3])
        new_time = x.shape[2]
        xc = self.torch.cat([history, x], dim=2)
        st[key] = xc[:, :, xc.shape[2] - ctx:, :]
        w = self.weights[prefix]
        b = self.decoder._g(prefix + "/conv/bias")
        out = self.torch.nn.functional.conv_transpose2d(
            xc, w.to(x.dtype), bias=b.to(x.dtype), stride=strides)
        t0, t1 = transpose_crop(kh, sh, pt[0], xc.shape[2], new_time)
        f0, f1 = transpose_crop(kw, sw, pf[0], xc.shape[3], xc.shape[3])
        return out[:, :, t0:t1, f0:f1]

    def batched_embeddings(self, emb_new, st):
        # Same prefix and residual units as the pinned _s_decode_emb.
        dec, ss, torch = self.decoder, self.ss, self.torch
        b, t, _ = emb_new.shape
        x = emb_new.permute(0, 2, 1).unsqueeze(-1)
        main = dec._conv1x1(x, "input_layer/conv1x1_first")
        sc = dec._conv1x1(x, "input_layer/shortcut_layer/conv1x1_b1")
        sc = ss.elu(sc)
        sc = dec._conv1x1(sc, "input_layer/shortcut_layer/conv1x1_b2")
        x = (main + sc).squeeze(-1).view(b, ss.INPUT_BINS, ss.INPUT_CHANNELS, t).permute(0, 2, 3, 1)
        x = dec._s_resunit(x, "input_layers_residual_unit", (1, 1), False, None, st, "ilru")
        rev = ss.RATIOS[::-1]
        kt = (max(3, 2 * rev[0][0]), max(3, 2 * rev[0][1]))
        x = dec._s_resunit(x, "decoder_0", rev[0], True, kt, st, "d0")
        # Group 0 and group 1 use the exact same weights. Batch along N,
        # preserving independent causal state slots; never mix channels.
        h = torch.cat(x.chunk(2, dim=1), dim=0)
        for i in range(1, len(ss.RATIOS)):
            stride = rev[i]
            kt = (max(3, 2 * stride[0]), max(3, 2 * stride[1]))
            h = dec._s_resunit(h, f"decoder_{i}", stride, True, kt, st, f"gb/d{i}")
        h = ss.elu(h)
        h = dec._s_conv2d(h, "output_layer/base_conv_last", 7, 7, st, "gb/out")
        return torch.cat(h.chunk(2, dim=0), dim=1)

    def __call__(self, emb, state):
        # Scoped calls compose with the existing stateful graph capture.
        # No permanent monkey patches to primitive methods.
        with ExitStack() as stack:
            if self.native:
                stack.enter_context(temporary_method(self.decoder, "_s_conv_transpose", self.native_transpose))
            if self.batch:
                stack.enter_context(temporary_method(self.decoder, "_s_decode_emb", self.batched_embeddings))
            return self.original_decode(emb, state)

    def verify(self):
        torch = self.torch
        audio_checks, cache_checks = [], []
        q = torch.arange(self.engine.cfg.num_codebooks, device=self.engine.device, dtype=torch.long)
        for offset in (0, 137):
            reference, actual = {}, {}
            for i in range(12):
                # Distinct deterministic code sequences, independent from
                # model RNG/sampling. Reset and exercise both startup prefixes.
                raw = ((q * (i + 1) + offset + 29 * i) % self.engine.quant.shape[1]).reshape(1, 1, -1)
                emb = self.ss.codes_to_embeddings(raw, self.engine.quant)
                ref_audio = self.original_decode(emb, reference)
                opt_audio = self(emb, actual)
                expected_shape = (1, 0 if i == 0 else self.frame_samples, 2)
                if tuple(ref_audio.shape) != expected_shape:
                    raise RuntimeError("Unexpected pinned SpectroStream startup/output shape")
                if i == 0:
                    compare_tensor(torch, ref_audio, opt_audio, "startup")
                else:
                    audio_checks.append(compare_tensor(torch, ref_audio, opt_audio, "PCM"))
                expanded = batch_state_to_reference(torch, actual) if self.batch else actual
                if expanded.keys() != reference.keys():
                    raise RuntimeError("Optimized decoder changed logical cache keys")
                for name, value in reference.items():
                    other = expanded[name]
                    if torch.is_tensor(value):
                        if not torch.is_tensor(other) or value.shape != other.shape or value.dtype != other.dtype:
                            raise RuntimeError(f"Optimized decoder changed cache layout: {name}")
                        # Verify all histories at the end of both changing
                        # sequences, and at the warm-up transition.
                        if i in (1, 11):
                            cache_checks.append(compare_tensor(torch, value, other, name))
                    elif value != other:
                        raise RuntimeError(f"Optimized decoder changed state counter: {name}")
        torch.cuda.synchronize()
        return {
            "phase": "MRT3 decoder optimization parity",
            "mode": self.mode,
            "native_transpose_kernels": len(self.weights),
            "batched_groups": 2 if self.batch else 1,
            "checked_audio_frames": len(audio_checks),
            "max_audio_relative_rmse": max(v[0] for v in audio_checks),
            "max_audio_relative_peak_error": max(v[1] for v in audio_checks),
            "checked_cache_tensors": len(cache_checks),
            "max_cache_relative_rmse": max(v[0] for v in cache_checks),
            "max_cache_relative_peak_error": max(v[1] for v in cache_checks),
            "numerical_gate_pass": True,
            "precision": "FP32; convolution algorithms may round differently; not bit-exact",
        }

    def install(self):
        self.decoder.decode_streaming = self
        print(json.dumps(self.report, indent=2), flush=True)
