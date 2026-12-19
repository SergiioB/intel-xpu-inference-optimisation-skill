# intel-xpu-inference-optimisation-skill

An open-standard agent skill for **hill-climbing local LLM serving speed, maximum context, and energy efficiency on Intel Arc Battlemage GPUs (`bmg_g21` & `bmg_g31`: B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B70) and Intel XPU GPUs** across **`xe-serve`**, **`vLLM XPU`**, **`TensorFold XPU`**, **`exl3xpu`**, **`llama.cpp SYCL`**, and **`Strata / XeStrata`**.

Distilled from months of measured campaigns across **9+ model families**, **68+ closed arms (`DNR-001`–`DNR-068` + `xe-serve` `v0.14`–`v0.17` silicon laws)** in the [Intel Arc Pro B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook), [`xe-serve`](https://github.com/SergiioB/xe-serve), and B70-DOCS research program, specialized end-to-end for Intel Xe2 silicon, Level Zero, OpenCL AOT, SYCL, Triton, and CUTLASS Xe2.

## Measured B70 Wins Distilled Into This Skill (32 GB Arc Pro B70, 150–230 W)

| Model Family / Engine | Lever | Measured Before → After |
|---|---|---|
| **Qwen3.8-27B (Dense 27B)**, 1× B70, TensorFold XPU | MLX 4-bit + DFlash2 + `XPU_ATTN_PREF=256` prefix-attn kernel + `--prompt-cache-gib` | **127 / 115 / 90 / 51 tok/s** code (`0 / 8K / 32K / 131K`), **`drafted == serial`**, warm follow-ups `0.3–1.1 s` up to 131K |
| **Qwen3.8-27B (Dense 27B)**, 1× B70, TensorFold XPU (`BiasCorr` v1) | Pos0-excluded Nagel `BiasCorr` (`+14.89 MiB`, `0.0051 bpw`) fused into FP32 epilogue (quiet-host Gate 5) | **WT2 KL `-23.9%` (`0.0506 -> 0.0385`), Code KL `-14.2%`, Spanish zero-shot `-17.1% / -12.7%`**, TTFT overhead **`<= +0.30%`** (`0–128K`), **`11/11` `drafted == serial`** on GPU0 & `--tp 2`; at **2.26 bpw**, same `14.9 MiB` vector rescues tasks **`31 -> 93/160` (`p=1.0e-12`)**, GSM8K **`8 -> 50/60`** |
| **Gemma-4-26B-A4B-it, compressed KV (`vllm-hf-int4-g16-xpu@v0.5.0`)**, 1× B70. Candidate, R4/R6 partial; greedy rates (`exactness-only`), `n=1` at 128K | `--kv-cache-dtype turboquant_k8v4` + plugin Xe2 TurboQuant attention (native XMX decode, rotated V, chunked-LSE prefill) | **`40.58 -> 68.69 tok/s` at 32K** vs BF16 KV; XMX vs Triton decode **`48.86` vs `20.13 tok/s` at 128K**; 262,144 max model length, served to 262,016 tokens; cached-position PPL `-0.33%` (CI includes 0); battery `20/26 -> 19/26` |
| **Qwen3.8-27B, compressed KV (`v0.5.0`)**, 1× B70. Candidate, R3/R4/R6 partial; greedy rates (`exactness-only`) | `turboquant_k8v4` / `turboquant_4bit_nc` | KV tokens **`96,779 -> 227,651`** (`k8v4`, `+0.06%` PPL, `7.7%` decode cost at 32K); **262,144 max model length** with `4bit_nc` (prompt 261,950 tokens, needle found at 262,044); battery `22/26` on all three KV dtypes |
| **Nanbeige4.3-33B, compressed KV (`v0.5.0`)**, 1× B70. Candidate, R3/R4/R6 partial; greedy rates (`exactness-only`) | `turboquant_k8v4`; rotated `turboquant_4bit_nc` | BF16 KV stops at 22,720 tokens; **`k8v4` serves 32K** (`18.25 tok/s`, `+0.16% / +0.01%` PPL in two boots); **`4bit_nc` serves 65,536**, needle found at 65,342; unrotated `4bit_nc` fails the 1% gate |
| **Gemma-4-26B-A4B-it (`HF-INT4-G16/2` + MoE Full-H GPTQ, `vllm-hf-int4-g16-xpu@v0.4.1`)**, 1× B70 | `--chat-template` calibration (`eval_start_pos=19`) + `V2_GPTQ_AUTO` parity arm + `--kv-cache-dtype auto` (`DNR-049`) + grouped MoE prefill (`3.5x`, `>11x` less weight read) | **KL `-68.0%` WT2 / `-69.9%` Code / `-66.7%` Chat** vs RTN; served PPL parity **PASS (`0.74% / 0.76%`, 2 boots identical)**; **`20/26` vs `17/26` RTN (`3 fixed, 0 broken`)**; **`86.0 / 58.2 / 40.5 tok/s`** (`0/8K/32K`, **`2.41x/3.71x`** vs `fp8` KV, `-44%` J/tok); `970 passed` GPU suite |
| **Nanbeige4.3-33B (`HF-INT4-G16/1` + V2 Full-H GPTQ, 2nd dense family)**, 1× B70 | Closed-loop Full-H GPTQ (`364/364` linears, `0` BiasCorr, `1,199` tensors SHA-256 verified) | **KL `-62.6%` WT2 / `-61.7%` Code** (W4A16) vs RTN; served PPL parity **PASS (`0.58% / 0.26%`)**; **`27.6 -> 23.2 tok/s`** (`0->32K` reasoning) |
| **Caveling 2 Mini (`caveman-so/caveling-2-mini`, Inkling 2 drop-in)**, 1× B70 | Tensor SHA-256 census (`168` BF16 attn tensors changed; NVFP4/MXFP8 experts & DSpark `k=7` byte-identical) + CUTLASS Xe2 + ESIMD + Hybrid SDPA | **`92.7 / 86.0 / 67.2 / 71.2 tok/s`** (`0/8/32/64K` `effort=0.9`, `10/12` finished answers), **`102.1 tok/s`** @ 8K `effort=0.2`, `8/8` quality + Vision OCR PASS |
| **Qwen3.8-27B (`HF-INT4-G16/1` + Closed-Loop V1-GPTQ, `Exp 19-Full`)**, 1× B70 | Exact V1 (`xe2_dpas_native_v1`, 0 kernel/format change, 0 BiasCorr, `4.255 bpw`) + Full-$H$ uncentered GPTQ (`261K` tok, `0.05/0.10/0.35` shrinkage) | **64L WT2 KL `-39.32%` (`0.0271 -> 0.01643`, Top-1 `95.01%`), Code KL `-30.44%` (`0.1290 -> 0.08972`, Top-1 `93.10%`)**, `p=1.00000`; **live `vllm serve` (`native`, `0` fallbacks)** WT2 PPL `7.956 -> 7.886`, Code `2.556 -> 2.518`, decode `29.92` vs `29.69 tok/s`; **beats Viterbi trellis `TFQ3-4b` DF by `-35%` WT2 / `-19%` Code** |
| **Qwen3.8-27B & 12 Families (`HF-INT4-G16` + `vllm-hf-int4-g16-xpu v0.2.0`)**, 1× B70 | `Had128NoPerm` (`/1`) + uniform `Had64` (`/2` MoE) + grouped MoE prefill + live `vllm serve` | Beats `MLX-4bit` **`12/12`** & `SymINT4-G128 RTN` **`11/11`** data-free (`< 0.5x` code KL vs shipped GPTQ); live `8K / 32K` prefill **`1.28x / 1.26x`**; `Exp 22` (`FP8` KV) wins full cold turns at `32K / 64K / 128K` (`+2.25 s / +4.51 s / +5.36 s`, `-3.0% to -7.0%` J) despite `-10%` decode; live quiet-host `Gemma-4-26B` multimodal MoE **`84.76 / 70.80 / 55.60 tok/s`**, grouped MoE prefill **`3.41x–3.52x`** (`M=512`), plain rotated 3-bit KV **`3.13x`** less drift than 1-bit QJL sketch |
| **Qwen3.8-27B**, 2× B70, TensorFold `--tp 2` | Peer-store collectives without remote atomics (PR `#3586`) | **165.5 / 143.0 / 117.5 / 76.8 tok/s** (`1.25×–1.5×` vs 1 card, `drafted == serial`); **250K bf16 KV @ 63.3 tok/s** |
| **Qwen3.8-27B**, 1× B70, `exl3xpu` | EXL3 4bpw + fp8 KV (`287K` pool) + int8 prefill + oneDNN SDPA | **245,583-tok real prompt** at model-card sampling (`63.25 tok/s` w/ MTP3; `426 tok/s` C16 aggregate; MTP off for exact one-shot code) |
| **Inkling 2 Mini (26.4B Native NVFP4/MXFP8 + Vision)**, 1× B70, vLLM XPU | PR `#69186` + AOT `bmg_g31` CUTLASS Xe2 + DSpark `k=7` + XPU 23-layer ViT + FP8 KV (`11x` Chunked-LSE) + AOT SYCL `M=1` decode | Greedy `39.7 → 95.1` (`2.4×`); card-sampling **80.4 → 55.3** (`0–104K`, `eff=0.2` **99.2**); **3,920** prefill; **`+71%` @ 256K `M=1` (`20.07 → 34.32 tok/s`)**; **8/8 text + 4/4 vision PASS**; **569K KV (512K)** w/ `+0.07%` PPL @ 245K & `2/2` recall @ 496K |
| **Nemotron-3.5-Lightning-30B-A3B**, 1× B70, vLLM XPU | GPTQ-INT4 G64 + DFlash `n=7` + grouped-topk patch + SSU B8/W4 tuning | **186.6 tok/s** (`p2048/g128`, 150 W) |
| **Qwen3.8-Flash-Next (125B-A6B)**, 1× B70, Strata SYCL | 16-byte aligned `IQ3_XXS` native pack + MTP (`--spec 4 --spec-min-p 0.5`) | **48.03 tok/s** decode / **989 tok/s** 8K prefill (**2.22×** decode / **5.2×** prefill vs dual-split llama.cpp) |
| **Qwen3.8-27B**, 1× B70, llama.cpp SYCL (`>= 2026-10-29`) | `#31125` DPAS flash-attn with `q8_0`/`q4_0` KV + `GGML_SYCL_TP_P2P=2` | 64K decode: `10.5` (`q5_0/q4_1`) → **22.3 / 23.9 tok/s** (**1.8×–2.1×**); 2-card peer-store allreduce `28.3 → 32.2` tg128 |
| **Ripple-65B Q4_K_M**, 2× B70, llama.cpp SYCL | `GGML_SYCL_F16=ON` + AOT `bmg_g31` | `pp2048` prefill: `218` → **720 tok/s** (**3.3×**), 11-turn 118K session `0.0%` sag |

## Repository layout

```text
PROMPT.md                                                   # Standalone prompt for any model/agent
skills/intel-xpu-inference-optimisation/
├── SKILL.md                                                # Agent skill entry point
├── PROMPT.md                                               # Copy of standalone prompt
├── references/
│   ├── field-manual-and-case-study.md                      # Complete Xe2 mental model, 8 habits, troubleshooting tree & full Inkling 2 Mini case study
│   ├── workflow-and-intake.md                              # Start here: 5-phase Day-0 intake, external-repo audit, op decomposition, kernel iteration & shipping
│   ├── ceilings.md                                         # Xe2 silicon datapaths (XMX FP16/INT8/INT4, 16B align), looped/MoE/SWA & P2P ceilings
│   ├── quantization.md                                     # 6 quant axes, 12-family HF-INT4-G16/BiasCorr study, v3.14.0 V1 bounds, 7 killed dead ends, Exp 19-Full 64L V1-GPTQ (-39.3% WT2 / -30.4% Code KL) & Exp 19-Live served-kernel A/B (PPL 7.956->7.886 / 2.556->2.518)
│   ├── kv-and-context.md                                   # K/V KL-divergence table (q8_0 vs q4_0 K cliff), 3.8x dense-vs-MoE KV, SWA mbt, 11-turn sag
│   ├── engines-and-topology.md                             # 6-engine capability matrix, 150W MoE vs 180W/230W Dense power sweet spots, dual-B70 TP2
│   ├── kernels-xe2.md                                      # Dual-zebin 128/256-GRF law, small-M DPAS/Digit-DPAS, AOT CUTLASS/SYCL/ESIMD, grouped MoE & closed Xe2 patterns
│   ├── levers.md                                           # Workload regime matrix + 15 ranked B70 levers across all 5 engines & 8+ models
│   ├── gotchas.md                                          # All 53 closed failure classes (DNR-001..053) & Intel XPU/SYCL/driver/profiling traps
│   ├── methodology.md                                      # 3-class correctness lanes, 24-point forensic audit checklist, multi-model adversarial swarm & falsification protocol
│   └── publishing.md                                       # Pinning, opt-in gating, sanitization, cookbook CI & 2x PIL result graphics
├── scripts/
│   ├── b70_preflight.py                                    # Read-only Intel GPU / VRAM / power / RAM preflight
│   └── b70_ceiling.py                                      # Stdlib-only Intel Xe2 roofline & SWA-KV calculator
└── examples/
    ├── inkling2-mini-b70.json                              # Looped native NVFP4/MXFP8 MoE + SWA + DSpark
    ├── qwen38-27b-dense-b70.json                           # Dense 27B 4bpw + fp8 KV + MTP3 / DFlash2
    └── nemotron35-30a3-b70.json                            # Hybrid Mamba2/MoE 30B-A3B + DFlash n7
```

## Quick start

### Install as a Devin CLI skill (global)
```bash
git clone https://github.com/SergiioB/intel-xpu-inference-optimisation-skill.git
mkdir -p ~/.config/devin/skills
cp -r intel-xpu-inference-optimisation-skill/skills/intel-xpu-inference-optimisation ~/.config/devin/skills/
```

### Run the included stdlib-only helpers
```bash
# Read-only Intel XPU host preflight (discovers Intel GPUs by PCI BDF, never remembered hwmon indices)
python3 skills/intel-xpu-inference-optimisation/scripts/b70_preflight.py

# Compute Intel Arc Pro B70 decode, prefill, speculative, and SWA-mbt ceilings
python3 skills/intel-xpu-inference-optimisation/scripts/b70_ceiling.py \
  --spec skills/intel-xpu-inference-optimisation/examples/qwen38-27b-dense-b70.json
```

## Companion repositories

- **Recipes, patches, and benchmark catalog:** [SergiioB/intel-arc-pro-b70-inference-cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook)
- **Out-of-Tree HF-INT4-G16 vLLM XPU Plugin (`v0.5.0`):** [SergiioB/vllm-hf-int4-g16-xpu](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) ([Technical Report Space](https://huggingface.co/spaces/SergiioB/hf-int4-g16-paper))
- **XeCores / B70 Launcher:** [SergiioB/b70-launcher](https://github.com/SergiioB/b70-launcher)

## License

MIT — see [LICENSE](LICENSE).