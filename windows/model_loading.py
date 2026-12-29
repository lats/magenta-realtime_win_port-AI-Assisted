# SPDX-License-Identifier: Apache-2.0
"""Keep the upstream loader and checkpoint semantics while avoiding FP32 CUDA allocation."""


def load_mrt2(factory, torch, size, strategy="auto"):
    if strategy not in ("auto", "cpu", "direct"):
        raise ValueError("Unknown MRT2 load strategy")
    if strategy == "auto":
        strategy = "cpu" if size == "mrt2_base" else "direct"
    if strategy == "direct":
        return factory(size=size, device="cuda", dtype=torch.bfloat16, compile=False)

    # The pinned MagentaRT2 constructor builds FP32 Depthformer parameters
    # and calls .to(device) BEFORE loading/casting BF16 checkpoint tensors.
    # On an 8 GiB card that transient FP32 Base allocation can exceed VRAM.
    # Load on CPU using the unmodified upstream checkpoint mapper instead.
    model = factory(size=size, device="cpu", dtype=torch.bfloat16, compile=False)
    # These three fields are precisely the device-resident parts of the
    # pinned upstream constructor. Codec inverse-window buffers stay FP32.
    model.model = model.model.to(device="cuda", dtype=torch.bfloat16)
    model.dec = model.dec.to(device="cuda")
    model.quant = model.quant.to(device="cuda")
    # Upstream conditioning and RNG paths read this attribute at call time.
    model.device = "cuda"
    return model


def cuda_memory_report(torch, phase):
    """Process allocator counters and device-wide free/total from CUDA."""
    free, total = torch.cuda.mem_get_info()
    mib = 1024 * 1024
    return {
        "phase": phase,
        "cuda_memory_mib": {
            "process_allocated": round(torch.cuda.memory_allocated() / mib, 1),
            "process_reserved": round(torch.cuda.memory_reserved() / mib, 1),
            "process_peak_allocated": round(torch.cuda.max_memory_allocated() / mib, 1),
            "device_free": round(free / mib, 1),
            "device_total": round(total / mib, 1),
        }
    }
