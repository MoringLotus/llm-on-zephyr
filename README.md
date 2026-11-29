# llm-on-zephyr

Out-of-tree Zephyr RTOS ARM64 SMP application running **Qwen3-0.6B (Q8_0)** inference with hand-tuned AArch64 **NEON `SDOT`** and **SME2 `SMOPA`** kernels, interactive Zephyr Shell chat, and zero modifications to upstream Zephyr.

## Architecture

```mermaid
flowchart LR
    U[Zephyr Shell UART Polling] --> M[main.c Chat & Bench]
    M --> T[tokenizer.c Byte-level BPE]
    M --> E[transformer.c Qwen3-0.6B]
    E --> TP[tp_zephyr.c 1:1 Pinned COOP SMP Pool + EL1 IRQ Shield]
    TP --> K1[kernels_arm64.S Packed 4-Row NEON SDOT]
    TP --> K2[sme_arm64.S Hybrid SME2 SMOPA Prefill]
    K1 --> MEM[2 MiB Block MMU Identity-Mapped Weights & Arena]
    K2 --> MEM
```

Key design highlights:
- **Zero upstream Zephyr edits**: freestanding T2 `west` manifest application (`west.yml`), using `-Wl,--wrap=z_arm64_el_highest_init` to avoid `CNTFRQ_EL0` write traps under Apple Silicon HVF.
- **Zephyr RTOS real-time execution**:
  - 1:1 CPU-pinned cooperative worker threads (`K_PRIO_COOP(2)`, `CONFIG_SCHED_CPU_MASK_PIN_ONLY=y`, `CONFIG_TIMESLICING=n`, `CONFIG_TICKLESS_KERNEL=y`).
  - Whole-burst EL1 IRQ shielding (`arch_irq_lock`) during active inference windows, released between tokens for responsive UART Shell I/O.
  - Polling UART Shell (`CONFIG_SHELL_BACKEND_SERIAL_API_POLLING=y`) to eliminate TX interrupt overhead while streaming tokens.
  - Static 2 MiB L2 block MMU regions (`arena_mem`, `model_mem`) with zero dynamic allocation (`malloc`-free) and ~2 ms cold boot.
- **AArch64 NEON + SME2 microkernels**:
  - Parallel 4-core Q8_0 weight repacking at `llm start` (~68 ms) into 4-row interleaved blocks with transposed FP16 scales for single sequential stream access.
  - Decode operator fusion (`qkv + QK-norm + RoPE + KV write + GQA`, `gate_up + SiLU + Q8_0 quant`, in-place worker residual add, parallel vocab chunk argmax) reducing dispatches from 141 to 113 per token, plus next-matrix 1 MiB L2 prefetch during barrier waits.
  - Hybrid batched prefill (up to 16 tokens/batch): 2 threads on SME2 `SMOPA` (8 rows x 16 tokens) + 2 threads on 4-token NEON `SDOT`, bit-exact with single-token decode.

## Benchmarks (Apple M5 Pro, Identical 4 vCPU / 2 GiB QEMU ARM64 HVF)

Both engines run inside the exact same QEMU virtualization boundary (`qemu-system-aarch64 -machine virt,gic-version=3 -accel hvf -cpu host -smp 4 -m 2G` under `taskpolicy -a -t 0 -l 0`) on **Qwen3-0.6B Q8_0** (greedy decoding, `--temp 0`, thinking disabled).

### Throughput Benchmark (`pp34` / `tg64`, 5x Strictly Alternated `Z-L-L-Z-Z-L-L-Z-Z-L`, 4 vCPU)

Measured with a 2.5 s cool-down interval before each run and matching host `vm.loadavg` (`3.2–4.3` in steady state; AC power, `powermode=1`). Both engines observe the same macOS host bimodal power state (sustained vs fast burst).

| Engine (4 vCPU QEMU ARM64 HVF) | Cold Boot + Load | `pp34` Median / Peak (tok/s) | `tg64` Median / Peak (tok/s) |
|---|---:|---:|---:|
| **Debian 13 Linux + `llama-bench` (`b12843`, CPU)** | ~7 s + ~1.3 s | **798.54** / 798.87 | 132.31 / 211.39 |
| **Zephyr RTOS (`NEON SDOT + SME2`)** | **~2 ms + ~68 ms** | 667.86 / 679.07 | **163.60** / **229.50** |

- **Decode (`tg64`)**: Zephyr outperforms Linux `llama-bench` by **+23.6% (`1.24x`)** on 5-run alternated median (`163.60` vs `132.31 tok/s`; **+29%** in steady quiet load `163.6–175.1` vs `131.4–134.4 tok/s`), and reaches **229.50 tok/s** (`143–145 GB/s` whole-token effective bandwidth, saturating the 4-vCPU HVF sequential read ceiling) vs `211.39 tok/s` in host fast-burst mode.
- **Prefill (`pp34`)**: Hybrid 2x SME2 + 2x NEON prefill reaches `667.86–679.07 tok/s` (**3.8x** faster than initial single-token prefill), preserving bit-exact 4-partial FP32 accumulation parity with decode, while `llama-bench b12843` reaches `798.54 tok/s`.

### Live 4-Turn Interactive Chat Comparison (`demo_zephyr_vs_llama_4core.mp4`)

| Turn | Zephyr RTOS HVF (4 vCPU) | Debian Linux `llama-cli` HVF (4 vCPU) | Speedup |
|---|---:|---:|---:|
| Model Load | 0.34 s (incl. QEMU + 2.24 ms boot + 68.4 ms load) | 1.28 s (excl. Linux boot) | 3.8x |
| Turn 1 (English, 3 sentences) | **191.5 t/s** (0.33 s) | 129.4 t/s (0.57 s) | **1.48x** |
| Turn 2 (Multi-turn set `42`) | **249.9 t/s** (0.07 s) | 160.8 t/s (0.15 s) | **1.55x** |
| Turn 3 (Multi-turn recall `42`) | **244.7 t/s** (0.08 s) | 152.6 t/s (0.11 s) | **1.60x** |
| Turn 4 (Chinese RTOS explanation) | **218.6 t/s** (0.17 s) | 141.5 t/s (0.39 s) | **1.54x** |
| **4-Turn Avg Decode** | **226.2 t/s** | **146.1 t/s** | **1.55x (+54.8%)** |

See [demo_zephyr_vs_llama_4core.mp4](demo_zephyr_vs_llama_4core.mp4) for the real-time 1.0x side-by-side terminal recording.

## Quick Start

### 1. Initialize Workspace with `west`

```bash
west init -m https://github.com/zevorn/llm-on-zephyr --mr main zephyr-llm-ws
cd zephyr-llm-ws
west update
```

### 2. Prepare Model Weights (`.asmbin` v2)

Export `Qwen/Qwen3-0.6B` to `.asmbin` v2 using [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`scripts/export_weights.py`) and place it at `models/qwen3-0.6b-q8_0.asmbin`.

### 3. Build

Interactive 4-core Zephyr Shell:

```bash
west build -s llm-on-zephyr -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=n
```

Automated parity + `pp34`/`tg64` sweep + per-stage profiler:

```bash
west build -s llm-on-zephyr -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t-bench -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=y
```

### 4. Run on macOS QEMU ARM64 HVF

```bash
./llm-on-zephyr/scripts/run_hvf.sh build-4t/zephyr/zephyr.elf 4 models/qwen3-0.6b-q8_0.asmbin
```

Inside Zephyr Shell:

```text
llm-zephyr:~$ llm start
llm-zephyr:~$ llm chat "Explain how a CPU cache works in 3 concise sentences."
llm-zephyr:~$ llm chat "My favorite number is 42. Reply with OK."
llm-zephyr:~$ llm chat "What is my favorite number?"
llm-zephyr:~$ llm clear
```

Available Shell commands: `llm start [threads]`, `llm chat "<text>"`, `llm prompt "<text>"`, `llm clear`, `llm think [0|1]`, `llm threads [n]`, `llm info`, `llm bench [tokens]`, `llm sweep`.

## References

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — Original x86-64 assembly Qwen3-0.6B inference engine, `.asmbin` v2 Q8_0 weight/tokenizer format, weight exporter (`scripts/export_weights.py`), and NumPy parity reference (`scripts/verify_ref.py`).
- [`zephyrproject-rtos/zephyr`](https://github.com/zephyrproject-rtos/zephyr) — Zephyr RTOS (`v4.5.0-rc2`), ARM64 SMP kernel, MMU, and Shell subsystem.
- [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) — Qwen3-0.6B model architecture, weights, and ChatML tokenizer/template.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — Reference baseline (`llama-bench` and `llama-cli` `b12843`) used for identical 4-vCPU ARM64 HVF benchmarking and side-by-side comparison.

## License

Apache-2.0. See [LICENSE](LICENSE).
