# Stage 4.1.1 — Crash Forensics & Partial Run Audit

Run directory analyzed:

`outputs/runs/run_20261201_155155/`

This document does not modify the run directory, does not restart training,
and does not change code or configuration.

## 1. Training completion status

- Last complete episode: 49
- Last complete global step: **9924**
- Expected total: 100000
- Completed fraction: 9.924%
- Optimization steps: 0
- Target updates: 0
- Checkpoints: 0 (checkpoint interval is 100 episodes; only 49 completed)
- Final summary: absent (normal termination did not occur)

The crash happened before `learning_starts=10000`, so no optimizer update had
run. Reward changes in this partial run are therefore random/exploration
behavior, not learned-parameter behavior.

## 2. Reward behavior analysis

Raw episode rewards (49 episodes):

```text
1,1,1,3,3,2,0,0,3,0,2,0,0,2,0,0,
0,0,2,0,2,2,1,1,2,2,3,0,3,2,0,3,1,
0,3,3,3,2,1,2,5,1,5,2,3,0,5,2,2
```

Summary:

- Overall mean reward: 1.6531
- Overall median reward: 2.0
- Overall max reward: 5.0
- Overall min reward: 0.0

Stage means:

- Episodes 1-16: mean 1.125, median 1.0
- Episodes 17-33: mean 1.412, median 2.0
- Episodes 34-49: mean 2.438, median 2.0

The last 16 episodes contain the only three reward=5 episodes (episodes 41,
43, 47). The rolling mean rises from 1.0 at episode 1 to 1.653 at episode 49.
Because epsilon was still high (0.91 at the end) and optimization had not
started, this rise cannot be interpreted as learning.

## 3. Episode length

- Overall mean episode length: 202.53 steps
- Stage means: episodes 1-16: 183.19; episodes 17-33: 187.12;
  episodes 34-49: 238.25
- Last episode length: 222

Episode lengths vary substantially and generally increased slightly in the
last third, but this is still within random-policy variation and does not by
itself indicate learned behavior.

## 4. Loss / Q-value availability

Training log rows (log interval 1000) through global step 9000:

- `last_loss`: empty for all rows.
- `last_q_value`: empty for all rows.
- `optimization_steps`: 0 for all rows.
- `target_updates`: 0 for all rows.

This is correct behavior: no optimizer update had occurred, so loss and
Q-value must be empty rather than fabricated.

Epsilon in training log:

- step 1000: 0.991009
- step 5000: 0.955009
- step 9000: 0.919009

Epsilon was still around 0.91 at the crash point.

## 5. Throughput and memory evidence

- Metadata start time: 2026-12-01 15:51:55.
- Core dump timestamp: 2026-12-01 15:52:20.
- Approximate wall time to crash: about 25 seconds.
- Approximate throughput: 9924 steps / 25 s ≈ 397 steps/s.

This is consistent with the 2,000-step pre-warm-up probe (378 steps/s) and is
a pre-optimization throughput only. Formal-run RSS was not recorded by the
training process, so formal peak RSS is **unavailable**; the 2,000-step probe
RSS must not be used as a substitute.

## 6. SIGILL diagnosis

Confirmed evidence:

- Signal: `SIGILL` (`Illegal instruction`), exit code 132.
- Crash PID: 14799.
- Faulting thread: OpenMP worker LWP 14810.
- Faulting library:
  `.../venv/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so`.
- Faulting function:
  `mkl_vml_kernel_sSqrt_Z0HAynn`.
- Faulting instruction:
  `vmovups zmm5, ZMMWORD PTR [rip+0x76ec78c]` referencing
  `vssqrt_data_avx512`.

The faulting instruction uses 512-bit `zmm` registers (AVX-512). The CPU is an
Intel Core i5-2540M (Sandy Bridge), whose flags include `avx` and `sse4_2` but
**not** `avx512f`. MKL VML dispatched an AVX-512 square-root kernel on a CPU
that does not support AVX-512, causing the illegal instruction.

High-level trigger caveat: the backtrace shows PyTorch's `at::native::sqrt_kernel`
calling MKL VML `vmsSqrt`, but because `optimization_steps=0`, the crash cannot
be attributed to an Adam optimizer step without additional evidence. The
confirmed root cause is the AVX-512 dispatch inside PyTorch/MKL VML; the exact
high-level PyTorch operation is not conclusively identified from the C++
backtrace alone.

## 7. Facts, likely causes, and unknowns

Confirmed facts:

- Training stopped at global step 9924 with SIGILL.
- No optimization had occurred.
- The crash is in `libtorch_cpu.so` MKL VML sqrt code.
- The faulting instruction is AVX-512 on a CPU lacking AVX-512.

Likely cause:

- PyTorch/MKL VML instruction-dispatch selects an AVX-512 kernel on a CPU that
  does not support it.

Unknowns:

- The exact Python-level PyTorch operation that triggered `sqrt_kernel`.
- Whether the same failure would recur in optimizer updates after warm-up.
- Whether a PyTorch environment variable or thread count can reliably avoid
  the AVX-512 path on this hardware.

## 8. Recommendations for the next formal run

- Do not restart training on this CPU with the current PyTorch CPU build until
  the AVX-512 dispatch issue is addressed.
- Consider forcing a non-MKL / non-AVX512 dispatch path for testing, or use a
  Colab GPU environment with the same config.
- Keep the existing partial run and CSV artifacts unchanged.
- Before any new run, confirm that a short optimizer path can execute without
  SIGILL on the chosen hardware.
