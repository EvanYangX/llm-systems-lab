"""Compare eager and SDPA training costs at the operator and decoder block levels."""

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch

from Chapter1.multi_head_attention import Transformer, attention


def make_case(scope, batch, heads, length, width, device, dtype):
    """Reuse the same inputs, parameters and output gradient for both implementations."""
    def sample(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

    if scope == "attention":
        inputs = tuple(sample(batch, heads, length, width) for _ in range(3))

        def forward(implementation):
            return attention(*inputs, implementation=implementation)
    else:
        hidden = heads * width
        block = Transformer(
            hidden, heads, d_ff=4 * hidden, dropout=0.0, rope_max_seq_len=length
        ).to(device=device, dtype=dtype)
        x = sample(batch, length, hidden)
        inputs = (x, *block.parameters())

        def forward(implementation):
            block.mha.implementation = implementation
            return block(x)

    grad_output = torch.randn_like(inputs[0]) / math.sqrt(inputs[0].numel())

    def train_pass(implementation):
        output = forward(implementation)
        grads = torch.autograd.grad(output, inputs, grad_outputs=grad_output)
        return output.detach(), grads

    return train_pass


def check(train_pass):
    """Check every output and gradient before accepting any timing samples."""
    expected, ref_grads = train_pass("eager")
    actual, grads = train_pass("sdpa")
    if actual.dtype == torch.float16:
        out_tol = dict(atol=4e-3, rtol=1e-2)
        grad_tol = dict(atol=1e-4, rtol=2e-2)
    else:
        out_tol = dict(atol=1e-5, rtol=1e-4)
        grad_tol = dict(atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(actual, expected, **out_tol)
    torch.testing.assert_close(grads, ref_grads, **grad_tol)
    return {
        "max_abs_output_error": (actual - expected).abs().max().item(),
        "max_abs_gradient_error": max(
            (a - b).abs().max().item() for a, b in zip(grads, ref_grads)
        ),
        "gradients_checked": len(grads),
    }


def measure(train_pass, args):
    results = check(train_pass)
    samples = {"eager": [], "sdpa": []}
    on_gpu = args.device == "cuda"
    for impl in samples:
        for _ in range(args.warmup):
            train_pass(impl)
    if on_gpu:
        torch.cuda.synchronize()

    # Alternate order to reduce bias from temperature and clock drift.
    for step in range(args.repeats):
        for impl in (list(samples) if step % 2 == 0 else list(reversed(samples))):
            start = time.perf_counter()
            train_pass(impl)
            if on_gpu:
                torch.cuda.synchronize()
            samples[impl].append((time.perf_counter() - start) * 1000)

    for impl, times in samples.items():
        peak = None
        if on_gpu:
            # Measure separately, relative to live inputs, parameters and caches.
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            train_pass(impl)
            torch.cuda.synchronize()
            peak = (torch.cuda.max_memory_allocated() - baseline) / (1024 ** 2)
        results[impl] = {
            "median_ms": statistics.median(times),
            "peak_mib": peak,
            "samples_ms": times,
        }
    results["speedup"] = results["eager"]["median_ms"] / results["sdpa"]["median_ms"]
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--json", type=Path, help="Save environment, errors and raw samples")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run with --device cpu --dtype float32.")
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("Use float32 for the CPU experiment.")
    if min(*args.lengths, args.batch, args.heads, args.head_dim, args.warmup, args.repeats) < 1:
        parser.error("Shapes, warmup and repeats must be positive.")
    if args.head_dim % 2:
        parser.error("RoPE requires an even head dimension.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env = {
        "python": platform.python_version(),
        "os": platform.system(),
        "torch": str(torch.__version__),
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "cuda_build": torch.version.cuda,
        "threads": torch.get_num_threads(),
    }
    config = {k: v for k, v in vars(args).items() if k != "json"}
    report = {"environment": env, "config": config, "cases": []}
    print(env)
    print(config)
    print("Scope       Length  Eager ms   SDPA ms   Speedup    Eager MiB   SDPA MiB")
    for length in args.lengths:
        for scope in ("attention", "block"):
            result = measure(
                make_case(scope, args.batch, args.heads, length, args.head_dim,
                          args.device, getattr(torch, args.dtype)),
                args,
            )
            report["cases"].append({"scope": scope, "length": length, **result})
            eager, sdpa = result["eager"], result["sdpa"]
            memory = (
                f"{eager['peak_mib']:12.2f} {sdpa['peak_mib']:10.2f}"
                if args.device == "cuda" else "         n/a        n/a"
            )
            print(
                f"{scope:10} {length:7} {eager['median_ms']:9.3f} {sdpa['median_ms']:9.3f}"
                f" {result['speedup']:8.2f}x {memory}"
            )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
