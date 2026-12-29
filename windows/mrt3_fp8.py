# SPDX-License-Identifier: Apache-2.0
"""Experimental native FP8 conditioning/temporal projection inference.

Only the pinned MRT3 encoder/temporal transformer blocks are changed.
The audio encoder/decoder, cache tensors, depth stack and logits retain
their original precision. The inference instance replaces BF16 weight
storage incrementally; checkpoint files are never modified or exported.
"""
import json
import math
import statistics

from quant_bench import fp8_quantize

PROJECTION_MAX_RMSE = 0.12
PROJECTION_MIN_COSINE = 0.985
MODEL_MAX_RMSE = 0.25
MODEL_MIN_COSINE = 0.95


def compare_tensors(torch, ref, actual):
    if ref.shape != actual.shape:
        raise RuntimeError(f"FP8 comparison shape mismatch: {ref.shape} != {actual.shape}")
    a, b = ref.float().flatten(), actual.float().flatten()
    if not bool(torch.isfinite(a).all().item()) or not bool(torch.isfinite(b).all().item()):
        raise RuntimeError("Non-finite FP8 startup comparison")
    error = (a - b).square().mean().sqrt()
    denominator = a.square().mean().sqrt().clamp_min(1e-12)
    # Zero reference/zero output is exact, even though cosine is undefined.
    cosine = (1.0 if bool(torch.equal(a, b)) else
              float(torch.nn.functional.cosine_similarity(a, b, dim=0).item()))
    rmse = float((error / denominator).item())
    if not math.isfinite(rmse) or not math.isfinite(cosine):
        raise RuntimeError("Non-finite FP8 startup metrics")
    return rmse, cosine


def summarize(values):
    if not values:
        raise ValueError("No FP8 comparison samples")
    return {
        "mean_relative_rmse": round(statistics.mean(v[0] for v in values), 6),
        "max_relative_rmse": round(max(v[0] for v in values), 6),
        "min_cosine_similarity": round(min(v[1] for v in values), 6),
    }


def passes_comparison(values, max_rmse, min_cosine):
    return (bool(values) and all(math.isfinite(r) and math.isfinite(c)
                                 and r <= max_rmse and c >= min_cosine
                                 for r, c in values))


class FP8Kernel:
    """One column-major packed weight, with the tested native CUDA operation."""
    def __init__(self, torch, module, name, transpose=False):
        self.torch = torch
        param = getattr(module, name)
        if param.dtype != torch.bfloat16 or param.device.type != "cuda":
            raise ValueError("FP8 conversion expects CUDA BF16 parameters")
        original_shape = tuple(param.shape)
        matrix = param.reshape(param.shape[0], -1)
        if transpose:
            matrix = matrix.t()
        self.k, self.n = matrix.shape
        if self.k % 16 or self.n % 16:
            raise ValueError(f"Unaligned FP8 projection: {self.k}x{self.n}")
        # Pack as N x K contiguous; pass K x N column-major into scaled_mm.
        packed, self.scale = fp8_quantize(torch, matrix.t().contiguous())
        self.weight = packed.t()
        self.weight_elements = param.numel()
        # Compare actual checkpoint projection with two deterministic rows
        # before releasing the original GPU storage. Every matrix is checked.
        rng = torch.Generator(device=param.device).manual_seed(1729)
        probe = torch.randn(2, self.k, device=param.device, dtype=torch.bfloat16, generator=rng)
        reference = probe @ matrix
        actual = self.project(probe)
        self.metrics = compare_tensors(torch, reference, actual)
        if not passes_comparison([self.metrics], PROJECTION_MAX_RMSE, PROJECTION_MIN_COSINE):
            raise RuntimeError(f"FP8 projection {name} ({self.k}x{self.n}) failed numerical check: "
                               f"relative RMSE={self.metrics[0]:.4f}, cosine={self.metrics[1]:.4f}")
        # Keep the original parameter name/shape and share packed storage.
        # No reference to the original BF16 parameter is kept after this
        # constructor finishes. The patched model is inference-only.
        stored = self.weight.t() if transpose else self.weight
        stored = stored.reshape(original_shape)
        if stored.data_ptr() != self.weight.data_ptr():
            raise RuntimeError("FP8 parameter reshape did not share storage")
        setattr(module, name, torch.nn.Parameter(stored, requires_grad=False))

    def quantize(self, x):
        if x.dtype != self.torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.k:
            raise ValueError("Unexpected FP8 activation shape or precision")
        if x.shape[0] != 2:
            raise ValueError("FP8 MRT3 mode currently requires two CFG rows")
        return fp8_quantize(self.torch, x)

    def project_quantized(self, pair):
        aq, a_scale = pair
        return self.torch._scaled_mm(aq, self.weight, scale_a=a_scale, scale_b=self.scale,
                                     out_dtype=self.torch.bfloat16, use_fast_accum=False)

    def project(self, x):
        return self.project_quantized(self.quantize(x))


class FP8Dense:
    def __init__(self, torch, dense):
        self.module = dense
        self.kernel = FP8Kernel(torch, dense, "kernel")

    def forward(self, x):
        result = self.kernel.project(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)
        return result if self.module.bias is None else result + self.module.bias


class FP8Attention:
    def __init__(self, torch, attn):
        self.attn = attn
        self.kernels = {name: FP8Kernel(torch, attn, name, transpose=(name == "o"))
                        for name in ("q", "k", "v", "o")}
        self.active = False
        self.clear()

    def clear(self):
        self.pending_value = None
        self.pending_quant = None
        self.next_part = None

    def end_scope(self):
        self.clear()
        self.active = False

    def begin_scope(self):
        self.clear()
        self.active = True

    def proj(self, h, w):
        # Upstream Q/K/V are separate weights but reuse the same normalized
        # activation in self-attention; cross-attention K/V share src.
        # Reuse only the FP8 activation and its scalar within the ordered
        # same-tensor Q->K->V sequence. Weights keep independent scales.
        if w is self.attn.q:
            part = "q"
            self.clear()
        elif w is self.attn.k:
            part = "k"
        elif w is self.attn.v:
            part = "v"
        else:
            raise ValueError("Unexpected MRT3 attention projection parameter")
        b, t, d = h.shape
        kernel = self.kernels[part]
        if (self.active and self.next_part == part and
                self.pending_value is h and self.pending_quant is not None):
            quant = self.pending_quant
        else:
            quant = kernel.quantize(h.reshape(b * t, d))
        if self.active and part != "v":
            self.pending_value, self.pending_quant = h, quant
            self.next_part = "k" if part == "q" else "v"
        else:
            self.clear()
        return kernel.project_quantized(quant).reshape(b, t, self.attn.heads, self.attn.head_dim)

    def out(self, ctx):
        b, t = ctx.shape[:2]
        return self.kernels["o"].project(ctx.reshape(b * t, -1))


def relevant_logits(torch, cfg, logits):
    return torch.stack([
        logits[:, qi, cfg.num_reserved_tokens + qi * cfg.codebook_size:
                       cfg.num_reserved_tokens + (qi + 1) * cfg.codebook_size]
        for qi in range(cfg.num_codebooks)
    ], dim=1)


def validation_inputs(torch, model, build_conditioning, index):
    cfg = model.cfg
    device = model.embedding.device
    style = [((index + 1) * 47 + i * 19) % 1024 for i in range(cfg.musiccoca_levels)]
    audio = [[(index * 91 + row * 53 + i * 137) % 1024
              for i in range(8)] for row in range(2)]
    rows = [build_conditioning(cfg, style if row == 0 else None, audio[row], None,
                               1.4, 0.6, 3.6) for row in range(2)]
    return (torch.tensor(rows, device=device, dtype=torch.long).reshape(2, 1, cfg.cond_channels),
            torch.tensor([0.0 if index == 0 else (0.7 if index % 2 else 1.0)],
                         device=device, dtype=torch.float32),
            torch.tensor([40], device=device, dtype=torch.long),
            torch.ones(1, device=device, dtype=torch.float32),
            torch.tensor([-0.7, -0.7, 3.0], device=device, dtype=torch.float32))


def collect_reference(torch, model, build_conditioning, count=4):
    device, dtype = model.embedding.device, model.embedding.dtype
    state = model.init_state(2, device, dtype)
    probes = []
    for index in range(count):
        cond, temp, top_k, alpha, guidance = validation_inputs(torch, model, build_conditioning, index)
        seed = 1729 + index
        rng = torch.Generator(device=device).manual_seed(seed)
        frame, state, temporal, logits = model.step(cond, state, temp, top_k, alpha,
                                                   generator=rng, return_debug=True, guidance=guidance)
        # No KV snapshots; sequential forced validation rebuilds its own
        # history using identical reference tokens. Save only small outputs.
        probes.append((cond, temp, top_k, alpha, guidance, seed, frame,
                       temporal, relevant_logits(torch, model.cfg, logits)))
    torch.cuda.synchronize()
    return probes


def validate_model(torch, model, probes):
    device, dtype, cfg = model.embedding.device, model.embedding.dtype, model.cfg
    state = model.init_state(2, device, dtype)
    temporal_metrics, logit_metrics = [], []
    agreement, token_count = 0, 0
    for cond, temp, top_k, alpha, guidance, seed, ref_frame, ref_temporal, ref_logits in probes:
        # Teacher force identical tokens so differing codebook samples do not
        # invalidate the numerical comparison. KV state still evolves using
        # the FP8 model's own projections on the same token prefix.
        rng = torch.Generator(device=device).manual_seed(seed)
        frame, state, temporal, logits = model.step(
            cond, state, temp, top_k, alpha, forced=ref_frame.reshape(2, cfg.num_codebooks),
            generator=rng, return_debug=True, guidance=guidance)
        if not torch.equal(frame, ref_frame):
            raise RuntimeError("FP8 teacher-forced reference tokens were not preserved")
        temporal_metrics.append(compare_tensors(torch, ref_temporal, temporal))
        logit_metrics.append(compare_tensors(torch, ref_logits, relevant_logits(torch, cfg, logits)))
        # Independent sample from the same conditioning/history and original
        # seed. The mirror row is duplicated, so count only the actual row.
        sample_rng = torch.Generator(device=device).manual_seed(seed)
        free = model.sample_frame(temporal, temp, top_k, generator=sample_rng, guidance=guidance)
        agreement += int((free[0] == ref_frame[0]).sum().item())
        token_count += ref_frame[0].numel()
    torch.cuda.synchronize()
    accepted = (passes_comparison(temporal_metrics, MODEL_MAX_RMSE, MODEL_MIN_COSINE)
                and passes_comparison(logit_metrics, MODEL_MAX_RMSE, MODEL_MIN_COSINE))
    return {
        "reference_frames": len(probes),
        "comparison": "sequential teacher-forced BF16/FP8 history; independent paired samples",
        "temporal_features": summarize(temporal_metrics),
        "selected_codebook_logits": summarize(logit_metrics),
        "same_seed_matching_tokens": agreement,
        "same_seed_total_tokens": token_count,
        "same_seed_token_agreement": round(agreement / token_count, 4),
        "numerical_gate_pass": accepted,
        "quality_note": "FP8 is approximate; synthetic startup comparisons do not establish audio quality",
    }


class MRT3FP8:
    def __init__(self, torch, model, build_conditioning, mode):
        if mode not in ("temporal", "temporal-ffn"):
            raise ValueError("Unsupported MRT3 FP8 mode")
        self.torch, self.model, self.mode = torch, model, mode
        self.attentions, self.kernels = [], []
        self.original_temporal = model.temporal_step
        with torch.no_grad():
            probes = collect_reference(torch, model, build_conditioning)
            # Install before graph capture. On any error the worker refuses
            # to start with a partially converted model; restart in BF16.
            for layer in (*model.encoder_layers, *model.temporal_layers):
                if mode == "temporal":
                    for attn in (layer.self_attention, layer.cross_attention):
                        if attn is not None:
                            opt = FP8Attention(torch, attn)
                            attn.proj, attn.out = opt.proj, opt.out
                            self.attentions.append(opt)
                            self.kernels.extend(opt.kernels.values())
                for dense in (layer.ffn.ffn_layer1, layer.ffn.ffn_layer2):
                    opt = FP8Dense(torch, dense)
                    dense.forward = opt.forward
                    self.kernels.append(opt.kernel)
            if self.attentions:
                model.temporal_step = self.temporal_step
            self.report = {
                "mode": mode,
                "quantized_projections": len(self.kernels),
                "bf16_weight_storage_replaced_mib": round(sum(k.weight_elements * 2 for k in self.kernels) / 2**20, 1),
                "fp8_weight_storage_mib": round(sum(k.weight_elements for k in self.kernels) / 2**20, 1),
                "projection_accuracy": summarize([k.metrics for k in self.kernels]),
                **validate_model(torch, model, probes),
            }
            print(json.dumps({"phase": "MRT3 FP8 startup comparison", **self.report}, indent=2),
                  flush=True)
            if not self.report["numerical_gate_pass"]:
                raise RuntimeError("MRT3 FP8 model numerical startup gate failed; see comparison report")

    def temporal_step(self, cond, state, dad_alpha):
        try:
            for attention in self.attentions:
                attention.begin_scope()
            return self.original_temporal(cond, state, dad_alpha)
        finally:
            for attention in self.attentions:
                attention.end_scope()
