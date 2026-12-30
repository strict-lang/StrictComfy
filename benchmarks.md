# StrictComfy Benchmarks

Measured on NVIDIA GeForce RTX 4090 (24 GB VRAM), 128 GB RAM, `480x832` (`480p` portrait snapped), `--quality fast` (`8` steps), `124` frames, resident `H3Video.exe`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`15.7 GB`), `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`21.0 GB`) + `minimax_h3_turbo_v4_step600_ema.safetensors`.

## Component Profile (Single Probes)
- `VideoVaeEncoder.Loaded` (`minimax_h3_video_vae_int8_convrot.safetensors`, `360.7 MB` encoder / `2450.2 MB` decoder): `14.383 s` cold (`2.1 s` warm OS cache), `1.07 GB` RAM; `PictureEncoding.Frame` `0.374 s`; first `Encode(Real)` `1.912 - 2.084 s`, warm `Encode(Real)` `0.206 s` (`Encode(Lean)` `0.124 s`).
- `QwenVision.Loaded`: `1.21 - 1.25 s` warm, `0.75 GB` RAM.
- `Qwen3` (`qwen3vl_32b_minimax_h3_nvfp4_awq`): `9.53 s` load in `GapProbe`, **`12.1 GB` RAM** (`12.85 GB` total with `QwenVision`, vs `25.12 GB` previously estimated via `1.6x` `Backend.EncoderGrowth`); warm prefill `3.93 s` (`8.63 s` incl. `4.7 s` first kernel compile).
- `GpuMemory.Evict`: `1.83 s`, `GpuMemory.Trim`: `0 s`.
- `VideoPreviewer.Loaded` (`taeh3.safetensors`): `1.48 s` warm.
- `H3Refiner.Loaded`: `0.43 s`, `Refine`: `0.03 s`.

## Before vs After (`480x832`, `fast` 8 steps, 124 frames)

| Scenario | Metric | Before | After | Speedup / Delta |
| --- | --- | --- | --- | --- |
| Cold start, first prompt and image | Sampling / Total | `13.02 s` / `50.42 s`* | `12.07 s` / `70.44 s`* | `-0.95 s` sampling (*OS cache variance on cold weights: `5+17.1 s` vs `16.9+24.3 s`) |
| Warm, same prompt and image | Keyframe (`Encoding 1 keyframe` -> next) | `2.03 s` | **`0.25 s`** | **`8.1x`** |
| Same inputs | Total | `17.08 s` | **`16.48 s`** | `-0.60 s` |
| Warm, changed prompt | Keyframe + vision prep | `3.49 s` | **`0.20 s`** | **`17.4x`** |
| Changed prompt | Prompt encode -> Sampling | `3.31 s` | **`2.76 s`** | `-0.55 s` |
| Changed prompt | Total | `22.10 s` | **`18.38 s`** | **`-3.72 s`** |
| Warm, changed image | Keyframe | `4.81 s` | **`0.23 s`** | **`20.9x`** |
| Changed image | Encoder reload / H3 free+reload | `15.9 s` / freed + `8.0 s` | **`0 s` / `0 s`** | Eliminated |
| Changed image | Sampling | `80.88 s` (`41.15 s` step 0) | **`12.47 s`** | **`6.5x`** |
| Changed image | Total | `124.28 s` | **`17.54 s`** | **`7.1x` (`-106.7 s`)** |
| Preview (with `--preview`, `Taeh3Decoder` cached) | Total (cold / warm previewer) | — | `24.17 s` / `22.36 s` | `0.19 s` / `0.42 s` keyframe; `2.30 s` / `2.11 s` encode -> sampling |
| Owner case (`368p` img 1 -> `480p` img 2 -> `480p` img 3, same prompt, `--preview`) | Run 2 / Run 3 (`480x832`, new image) | `124.28 s` (cold Run 4: `119 s` + reloads) | **`17.94 s` / `17.16 s`** | `0.28 s` / `0.22 s` keyframe; `Using cached prompt conditioning` (`0 s` encoder, `0 s` H3 reload, `0.18 s` / `0.15 s` -> sampling) |

## Retest, 24 December 2026 (Strict `a39e4ac3`, commit `644815aa`)

Same card. Other programs used 10 to 70 % of the processor, so loading times vary. Sampling is the number to compare.

| Program | Case | Before | Now |
| --- | --- | --- | --- |
| MossImage | `704x1280`, `best`, 8 steps, warm image, sampling | `0.87 - 0.89 s` | `0.86 s` |
| MossImage | resident, new prompt, total | not measured | `1.30 s` |
| H3Image | `1024x1024`, warm image, sampling | `0.58 s` | `0.58 s` |
| H3Video | `480x832`, `fast`, 124 frames, no image, sampling, program of `4692d4db` and today's one after the other | `10.7 - 11.1 s` | `10.8 s` |

### New installation, 30 December 2026 (Strict `6c0eb8b1`, driver 621.47)

Same card and memory, Windows installed anew, no overclock any more (before `+98 MHz` core and `+198 MHz` memory). Other programs were running beside it, except for the two H3Video rows: measured on the quiet computer, 3 warm runs of each program in turn. Best and worst of the warm runs.

| Program | Case | 24 or 25 December | Now |
| --- | --- | --- | --- |
| MossImage | `704x1280`, `best`, 8 steps, known prompt, sampling | `0.86 s` | `0.93 - 1.24 s` |
| MossImage | resident, new prompt, total | `1.30 s` | `2.02 s` |
| H3Image | `1024x1024`, second image of a run, sampling | `0.58 s` | `0.57 - 0.70 s` |
| H3Image | new prompt with H3 loaded, total | `32.3 s` | `31.1 s` |
| H3Video | `480x832`, `fast`, 124 frames, no image, sampling | `10.8 s` | `12.38 - 12.65 s` |
| H3Video | the same with the program of 30 November | not measured | `12.64 - 12.81 s` |

The first H3Video run after loading is faster than the warm ones, the cause is not known: `11.78 - 11.97 s`, program of 30 November `11.60 - 11.65 s`. The program of 30 November is older than the `10.8 s` of 24 December and just as slow now, so a change in the program is unlikely to be the cause of the difference.

### H3 Video memory, 25 December 2026 (Strict `4c2c072f`)

`480x832`, `fast`, 124 frames, start image, 128 GB RAM, RTX 4090. RAM is what the program and its text encoder process really hold, without the driver's mirror of the card's memory. The card held at most 22.3 GB.

| Case | RAM before | RAM now | Time now |
| --- | --- | --- | --- |
| New prompt, cold start | up to `57 GB` | `27.7 GB` | not measured, the machine stood still for 44 s |
| Known prompt, cold start | `27.7 GB` | `27.8 GB` | `29.9 s` total, `12.7 s` sampling |
| New prompt with H3 loaded, 35 GB free | ended by a watcher script at `37.5 GB`, still loading | `28.7 GB` | `42.1 s` total, `12.7 s` sampling |

In the last case H3 and the text encoder are loaded one after the other. With about 75 GB of free RAM or more both stay loaded.

H3 Image, `1024x1024`, two pictures per run, 64 GB free at the start: `25.4 GB` for new prompts. With both models kept it was `44.8 GB` when a watcher script ended it. A new prompt takes `36.4 s` from a cold start and `32.3 s` with H3 loaded, a known prompt `2.35 s`.

H3 Video with a start image, known prompt, `--local`, program of `4692d4db` and today's in turn, two videos each: sampling `12.4 - 12.9 s` before, `12.7 - 13.1 s` now.
