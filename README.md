# glimmer-turbo-4090

**RTX 4090 (`sm_89`) specialization of [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) + [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) (v0.4.1)** for running **Meta Muse Glimmer 1.5 30B INT4 + DFlash-2** on a single 24 GB RTX 4090 — **100% lossless (`Q4_U` + full `q8_0` KV cache, 512K context)**.

- **2.3× faster than stock `llama.cpp`** (~120 → **275 tok/s** weighted across 5 real `temp=1.0` tasks; **315 tok/s** greedy, **368+ tok/s** code refactor, **670+ tok/s** JSON)
- **+10–18% faster than upstream `glimmer-turbo` (3090-tuned) on the same RTX 4090** (same-clock A/B: **+8.6%** at 60K context, **+12.5%** on `n=32` draft trees, plus **+3–7%** from 4090-retuned draft tree growth; **+35%** 20K prefill via v0.4.1 IMMA S8)
- **2.5× context**: **512K lossless `q8_0` KV** in 24 GB VRAM (no lossy sparse KV tricks; optional hybrid `q4_1/q8_0` KV saves ~1.4 GiB)
- **1.8× faster cold load**: **~12s** (down from 21.7s cold mmap) via custom single-pass `O_DIRECT` + async pinned DMA `Q4_U` loader with zero OS page cache pollution
- **Dynamic `-np 2` concurrency**: keeps full draft tree at `N=1` and delivers **~237 tok/s** aggregate at `N=2` with unified KV

> Looking for the original upstream documentation and RTX 3090 benchmarks? See [README.upstream.md](README.upstream.md).

---

## Why an RTX 4090 (`sm_89`) Specialization?

Upstream `glimmer-turbo` was tuned on an **RTX 3090** (**82 SMs, 6 MB L2**). An **RTX 4090** has a very different balance (**128 SMs, 72 MB L2** — 1.56× more SMs and **12× larger L2**). Running 3090 schedules on a 4090 leaves waves under-filled and thrashes the L2 cache.

This fork adds two focused C++/CUDA patches on top of the v0.4.1 patch stack (all strictly lossless — identical quantized weights and exact rejection sampling):

### 1. `patches/v041/glimmer-sm89-4090.patch`
- **L2-preserving streaming loads (`ld.global.cs`)**: Muse Glimmer 1.5's 39 sliding-window attention (SWA) layers hold only **43.4 MB** of `q8_0` KV — which fits **completely inside the 4090's 72 MB L2**. Switching weight loads from `ld.global.cg` to evict-first `ld.global.cs` stops 15 GB of once-read weights from evicting the hot SWA KV cache.
- **128-SM `Q4_U` kernel schedules (`u4_select_sm89_p3`)**: Replaces 3090 wave stragglers (e.g. `nt=3` launching 86/139 blocks across 128 SMs) with 4090-autotuned schedules (`SWIGLU`: `nt=2,nw=1,nv=2` zero-sync; `LORA`/`SMALL`: `nt=1,nw=3`).
- **Dynamic SM attention chunking (`so_attn_chunks` / `so_s1_chunks`)**: Scales FlashAttention split chunks with the actual device `nsm` (`128` on 4090 instead of hardcoded `82`/`80`/`164`).

### 2. `patches/v041/glimmer-dio-q4u.patch`
- Upstream `--load-mode dio` skipped `Q4_U` tensor packing (guarded behind `use_mmap &&`), silently dropping decode throughput by ~35% and adding +1.2 GB VRAM.
- Implements a single-pass `O_DIRECT` + 4-buffer pinned host async DMA loader with full per-block uniformity verification (`LLAMA_Q4U=force`), cutting cold start from **21.7s → ~12s** with zero Linux page cache pollution.

### 3. 4090-Retuned Draft Tree Growth (`SPEC_TREE_GROW=0.01,0.03,0.06`)
- Upstream's `SPEC_TREE_GROW=0.01,0.5,0.8` was calibrated for 3090 where growing from `n=16` to `n=24/32` was expensive — on a patched 4090 it pins **98% of steps at `n=16`** (`n=32` triggers 0%).
- Because our `sm_89` patch cuts `n=24/32` marginal cost to just +1.6–2.0 ms on 4090, relaxing `SPEC_TREE_GROW` to `0.01,0.03,0.06` yields a `71% / 23% / 7%` (`n16/n24/n32`) mix — saturating the full `N=32` acceptance ceiling for only +0.5 ms/step average overhead (**+3–7%** lossless throughput across all prompt types).

### 4. Integrated v0.4.1 Stack (`ApatheticMioz/glimmer-turbo-win`)
- Pure C++/CUDA v0.4.1 patches (SHA-256 verified): dynamic `-np 2` unified-KV concurrency (full draft tree when `N=1`), hybrid KV (`q4_1` global + `q8_0` SWA), mask-free attention (`GLIMMER_MASK_FREE=1`), and IMMA S8 prefill (**+35%** at 20K context).

---

## Benchmarks (RTX 4090 24 GB, Linux / WSL2)

All runs use official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and warm-state timing (cold load discarded). Stock-clock and VRAM-OC runs are reported separately.

### Same-Clock Kernel A/B (Stock 4090 Clocks, `glimmer-sm89-4090.patch` vs Upstream 3090 Schedules)

| Workload | Upstream 3090 schedules on 4090 | `glimmer-turbo-4090` (`sm_89`) | Gain |
|---|---:|---:|---:|
| 60K context (`n=16`, `q8_0` KV) | `23.66 ms/step` (`176.0 tok/s`) | **`21.43 ms/step` (`191.1 tok/s`)** | **`+8.6%`** |
| `n=32` draft tree (JSON) | `26.39 ms/step` (`289.5 tok/s`) | **`23.95 ms/step` (`325.7 tok/s`)** | **`+12.5%`** |
| 20K context prefill (v0.4.1 IMMA S8) | `~3,160 tok/s` | **`~4,275 tok/s`** | **`+35%`** |
| Cold load (full `Q4_U`, cold cache) | `21.7 s` (`mmap`) | **`~12.0 s` (`dio` + DMA)** | **`1.8×`** |

### Draft Tree Threshold A/B + End-to-End Speed (RTX 4090 @ `11,412 MHz` VRAM OC, `2,715 MHz` Core)

5 diverse prompts (Chinese prose, English advice, Python coding, Python refactoring, JSON) + 20K log analysis:

| Setting (`SPEC_TREE_GROW`) | `temp=1.0` (6-seed pooled, 30 runs) | Greedy (6 prompts, warm 64–67°C) | Step latency (`temp=1.0`) | `n16 / n24 / n32` |
|---|---:|---:|---:|---|
| Upstream default (`0.01,0.5,0.8`) | `259.5 tok/s` (`264.5` retest) | `293.8 tok/s` (`5.39` tok/step) | `18.5 ms/step` | `98% / 2% / 0%` |
| Conservative (`0.01,0.05,0.10`) | `275.0 tok/s` | `295.0 tok/s` (`5.68` tok/step) | `18.7 ms/step` | `81% / 15% / 5%` |
| **4090 default (`0.01,0.03,0.06`)** | **`275.2 tok/s` (`+6.0%`)** | **`315.2 tok/s` (`+7.3%`, `5.79` tok/step)** | **`18.4 ms/step`** | **`71% / 23% / 7%`** |

- Per-category highlights (`temp=1.0`, `0.01,0.03,0.06`): **~193 tok/s** Chinese prose, **~190 tok/s** English advice, **~250 tok/s** Python coding, **~360–369 tok/s** code refactor, **~670–680 tok/s** JSON.
- 2-way concurrent (`-np 2 --kv-unified`): **~237 tok/s** aggregate (stock clock).
- VRAM footprint at 512K full `q8_0` `-np 2`: **~21.8–22.9 GiB** (use `KV_MODE=hybrid` to free ~1.4 GiB if desktop apps share VRAM).

> *Standard 9-prompt `bench/bench.py` same-clock comparison table (stock `llama.cpp` vs upstream `glimmer-turbo` vs `glimmer-turbo-4090`) will be added here next.*

---

## Quickstart (Linux / WSL2, RTX 4090)

### Option 1: Prebuilt Linux `sm_89` Binary (GitHub Releases / Actions)
Download the `glimmer-turbo-4090-sm89-cu13.5.tar.gz` archive (built with CUDA 13.5, `-DGGML_NATIVE=OFF`, AVX2/FMA/F16C/AVX-VNNI, 0 AVX-512), extract it, place the two official GGUFs in `./models` (or set `MODELS=/path/to/models`), and run:

```bash
MODELS=/path/to/muse-glimmer-1.5 ./run.sh
```

### Option 2: Build from Source

Requires CUDA 13.x toolkit (`nvcc`), `cmake`, `git`, `curl`, and a C++ compiler:

```bash
git clone https://github.com/shan-mx/glimmer-turbo-4090 && cd glimmer-turbo-4090
./install.sh          # fetches pinned llama.cpp, applies all 8 patches, builds sm_89, downloads models
./run.sh              # starts OpenAI-compatible server on http://127.0.0.1:8080/v1
```

Already have the GGUF files? Run `./install.sh --build-only`, then `MODELS=/path/to/folder ./run.sh`.

---

## Configuration & A/B Switches

All 4090 optimizations are enabled automatically on `sm_89` GPUs and can be toggled at runtime without recompiling:

| Variable | Default | Purpose |
|---|---|---|
| `CTX` | `524288` | Context size (`524288` fits full `q8_0` in 24 GB) |
| `NP` | `2` | Parallel slots (`1` = single-slot; `2` = unified KV + tree at `N=1` + 2-way conc) |
| `KV_MODE` | `q8` | `q8` (lossless full `q8_0`) or `hybrid` (`q4_1` global + `q8_0` SWA, saves ~1.4 GiB) |
| `LOAD_MODE` | `dio` | `dio` (single-pass `O_DIRECT` + DMA `Q4_U`, ~12s) or `mmap` |
| `SPEC_TREE_GROW` | `0.01,0.03,0.06` | 4090 draft tree growth thresholds (`0.01,0.05,0.10` = conservative; `0.01,0.5,0.8` = 3090 upstream) |
| `GLIMMER_SM89_U4` | `1` (on `sm_89`) | Set `0` to revert to upstream 3090 `u4_select` for A/B testing |
| `GLIMMER_SM89_ATTN` | `1` | Set `0` to revert to hardcoded 82-SM attention chunking |
| `GLIMMER_U4_CS` | `1` (on `sm_89`) | `ld.global.cs` evict-first weight loads to preserve 72 MB L2 (`0` = `ld.global.cg`) |
| `GLIMMER_U4_{SWIGLU,LORA,SMALL}` | `4, 2, 2` | Live `Q4_U` tile/warp schedule overrides on `sm_89` |

---

## 中文简介

本项目是基于 [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) 与 [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) (v0.4.1) 的 **RTX 4090（`sm_89`，128 SM + 72 MB L2）特化分支**，用于单卡 24 GB 运行 Meta **Muse Glimmer 1.5 30B INT4 + DFlash-2**：

- **全程无损**：原生 `Q4_U` 权重 + 512K 全 `q8_0` KV 缓存（不依赖有损稀疏压缩）
- **4090 专属优化**：`ld.global.cs` 保护 72 MB L2 让 43.4 MB 的 39 层 SWA KV 常驻 L2、128-SM 核调度重排、动态 `nsm` 注意力切块、4090 重标定草稿树阈值（`0.01,0.03,0.06`）、以及单趟 `O_DIRECT` + 异步 pinned DMA 满血 `Q4_U` 加载（冷启动 21.7s → ~12s）
- **实测成绩**：相比原版 `llama.cpp` 提速约 **2.3×**、上下文 **2.5×**（200K → 512K）、冷启动 **1.8×**；相比原版 `glimmer-turbo`（3090 调参跑在 4090 上）同频纯软件再提速 **10%–18%**（60K 长文 +8.6%，`n=32` 树 +12.5%，树阈值再叠加 +3–7%，20K Prefill +35%）。

---

## Credits & License

- **[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo)**: Core `Q4_U` INT4 tensor core kernels, DFlash-2 draft tree + suffix lookup, fused attention/drafter ops, and benchmark harness ([original README](README.upstream.md)).
- **[ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win)**: v0.4.1 dynamic `-np` concurrency, unified/hybrid KV, mask-free attention, and IMMA S8 prefill patches.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** & **Meta Muse Glimmer 1.5**.

MIT License (`LICENSE`, `LICENSE.llama.cpp`), matching upstream `glimmer-turbo` and `llama.cpp`.
