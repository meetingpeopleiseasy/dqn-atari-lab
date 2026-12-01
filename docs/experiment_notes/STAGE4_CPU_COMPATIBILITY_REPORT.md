# Stage 4.1.2 — MKL ISA Restriction & CPU Compatibility Test

No project code, formal configuration, or existing run output was modified. No
formal training was restarted.

## 1. Environment

- Python executable:
  `/home/friedrich/Projects/rl-atari/dqn-atari-lab/.venv/bin/python`
- PyTorch: `2.15.0+cpu`
- `torch.backends.mkl.is_available()`: True
- `MKL_ENABLE_INSTRUCTIONS`: unset before the tests
- CPU: Intel Core i5-2540M, flags include `avx`, `sse4_2`; no `avx2`, no
  `avx512`

## 2. MKL restriction behavior

With `MKL_ENABLE_INSTRUCTIONS=AVX`, MKL printed:

```text
Support of Intel(R) Advanced Vector Extensions (Intel(R) AVX) enabled only
processors has been deprecated. Intel oneAPI Math Kernel Library will use
Intel(R) Streaming SIMD Extensions 4.2 (Intel(R) SSE4.2) instructions instead.
```

So the restriction was recognized, but MKL downgraded to SSE4.2 rather than
AVX-only.

## 3. Test results

### 3.1 Basic PyTorch operations

`torch.matmul` and `torch.sqrt` on CPU tensors passed with
`MKL_ENABLE_INSTRUCTIONS=AVX`.

### 3.2 CNN forward and backward

The existing DQN CNN forward, loss, and backward passed.

### 3.3 Adam optimizer

100 consecutive real Adam optimizer steps passed with finite losses.

### 3.4 Intermittent SIGILL observation

The first combined test process with `MKL_ENABLE_INSTRUCTIONS=AVX` still
crashed with SIGILL (exit 132) before producing unbuffered output. Re-running
the same combined sequence with unbuffered output passed, and every isolated
subtest passed. This indicates the AVX restriction does **not** reliably
eliminate the intermittent native crash on this CPU.

### 3.5 Real ALE + ReplayBuffer integration test

Configuration base: `breakout_formal.json`, with only these temporary in-memory
overrides for the test:

- `learning_starts=1000`
- `max_steps=3000`
- `checkpoint_interval=0`

No output was written to `outputs/runs/`.

Results:

- environment steps: 3000
- optimization steps: 2001
- wall time: 213.564 s
- environment steps/s: 14.047
- optimization steps/s: 9.37
- max RSS: 422.6 MiB
- loss count: 2001
- all losses finite: True
- first loss: 0.01831
- last loss: 0.01451
- episodes: 17
- SIGILL: none in this run

## 4. Conclusion

- `MKL_ENABLE_INSTRUCTIONS=AVX` is recognized but is downgraded to SSE4.2.
- Basic ops, CNN forward/backward, Adam, and a real ALE+ReplayBuffer run with
  ~2000 optimizer updates all passed in isolation.
- One combined test still produced SIGILL even with the restriction, so local
  CPU stability is not guaranteed.

Recommendation: do not trust the local CPU for a multi-hour formal run based
only on this test. Prefer Colab GPU, or run a longer stability test before
deciding to restart Stage 4.1 locally.
