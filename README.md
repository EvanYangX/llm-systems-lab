# LLM Systems Lab · PyTorch training benchmarks

[中文](README.zh-CN.md) · [MiniGPT](Chapter1/multi_head_attention.py) · [Benchmark](benchmarks/attention.py) · [Raw measurements](benchmarks/rtx4060.json) · [EvanYangX/llm-systems-lab](https://github.com/EvanYangX/llm-systems-lab)

**How much of a faster attention operation survives inside a Transformer block?**

This lab follows one PyTorch decoder from individual operations to training workloads. The first experiment compares explicit causal attention with PyTorch scaled dot-product attention (SDPA). A single switch changes the implementation in both the benchmark and the original MiniGPT.

## Experiment 01 · From attention to a decoder block

On one RTX 4060 Laptop GPU, switching to SDPA at 1,024 tokens gave a **3.60× speedup for attention** and **1.25× for the block**. The block still pays for projections, normalization, RoPE, residuals and the SwiGLU network. Its incremental peak fell by **81.43 MiB**. This measurement covers one forward and backward pass, excluding the optimizer and data loading.

| Scope | Tokens per sequence | Eager (ms) | SDPA (ms) | Speedup | Peak MiB, eager → SDPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 256 | 1.574 | 0.653 | **2.41×** | 9.06 → 4.53 |
| Decoder block | 256 | 8.237 | 6.807 | **1.21×** | 20.07 → 18.02 |
| Attention | 512 | 1.913 | 0.694 | **2.76×** | 34.25 → 7.06 |
| Decoder block | 512 | 9.871 | 8.314 | **1.19×** | 49.27 → 41.05 |
| Attention | 1024 | 4.003 | 1.112 | **3.60×** | 133.00 → 14.13 |
| Decoder block | 1024 | 9.707 | 7.741 | **1.25×** | 147.53 → 66.10 |

These are median wall times from one Windows run with Python 3.12.14, PyTorch 2.11.0+cu128 and FP16. Batch size was 2 with 8 heads of width 64. **Compare implementations within a row.** The small differences in block latency between 512 and 1,024 tokens warrant more runs under controlled clocks before drawing a scaling curve.

## Reproduce

Use Python 3.12 and a [PyTorch build for your platform](https://pytorch.org/get-started/locally/). Activate a virtual environment, clone the repository and run the tests and benchmark. Skip the install line when using a compatible preinstalled build.

```bash
git clone https://github.com/EvanYangX/llm-systems-lab.git
cd llm-systems-lab
python -m pip install torch==2.11.0
python -m unittest discover -s tests -v
python -m benchmarks.attention
```

The default benchmark uses FP32 on one CPU thread. For the GPU configuration above, install a CUDA-enabled PyTorch build and run the following command. It writes each sample and the maximum numerical errors to a new local report.

```bash
python -m benchmarks.attention --device cuda --dtype float16 --batch 2 --heads 8 --head-dim 64 --lengths 256 512 1024 --warmup 10 --repeats 30 --json local-results.json
```

Use shorter sequences on memory-constrained hardware. Inspect the [recorded samples](benchmarks/rtx4060.json) to compare configurations. PyTorch selects the SDPA backend, so the result applies to the selected implementation on this machine. The benchmark does not identify a specific fused kernel.

## What the benchmark measures

- **Attention** takes precomputed Q, K and V tensors of shape `[batch, heads, length, head_dim]`. The eager path builds the full score matrix and causal mask. Both paths compute gradients for Q, K and V.
- **Decoder block** starts from hidden states. Both paths share the same parameters, activations and upstream gradient. Each pass differentiates the output with respect to the input and all 18 parameter tensors. Dropout is disabled for comparison.
- **Correctness** runs first. Each case checks the output and every gradient with dtype-specific tolerances in [`check()`](benchmarks/attention.py). The [test suite](tests/test_attention.py) also checks causal masking, double-precision gradients and a MiniGPT update.
- **Timing** uses 10 warmups per implementation in the GPU run and then alternates order over 30 pairs of measurements. Each GPU pass ends with a synchronization. Latency includes Python dispatch and autograd. Speedup is the ratio of median eager time to median SDPA time.
- **Peak memory** comes from a separate pass. The report subtracts live tensor bytes before that pass from the peak allocated by PyTorch. CPU rows omit memory. Persistent weights, driver allocations and allocator reservations are outside this metric.

## Explore MiniGPT

```bash
python -m Chapter1.multi_head_attention --steps 2 --implementation eager
python -m Chapter1.multi_head_attention --steps 2 --implementation sdpa
```

The [original walkthrough in Chinese](Chapter1/notebook.md) traces causal masking, RoPE, SwiGLU, tied embeddings, AdamW and greedy decoding. Inputs are independent random token IDs. This exercise checks the training and generation paths. Its loss and generated IDs say nothing about language quality.

## Next questions

1. How do the block-level gains change when the optimizer and multiple layers enter the timing window?
2. Which activations are worth recomputing at longer sequence lengths?
3. With multiple GPUs, how much collective communication remains visible on the training critical path?
