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
| Run A (cold start, prompt 1 + img 1) | Sampling / Total | `13.02 s` / `50.42 s`* | `12.07 s` / `70.44 s`* | `-0.95 s` sampling (*OS cache variance on cold weights: `5+17.1 s` vs `16.9+24.3 s`) |
| Run B (warm, same prompt 1 + img 1, cached context) | Keyframe (`Encoding 1 keyframe` -> next) | `2.03 s` | **`0.25 s`** | **`8.1x`** |
| Run B | Total | `17.08 s` | **`16.48 s`** | `-0.60 s` |
| Run C (warm, NEW prompt 2 + img 1) | Keyframe + vision prep | `3.49 s` | **`0.20 s`** | **`17.4x`** |
| Run C | Prompt encode -> Sampling | `3.31 s` | **`2.76 s`** | `-0.55 s` |
| Run C | Total | `22.10 s` | **`18.38 s`** | **`-3.72 s`** |
| Run D (warm, same prompt 2 + NEW img 2) | Keyframe | `4.81 s` | **`0.23 s`** | **`20.9x`** |
| Run D | Encoder reload / H3 free+reload | `15.9 s` / freed + `8.0 s` | **`0 s` / `0 s`** | Eliminated |
| Run D | Sampling | `80.88 s` (`41.15 s` step 0) | **`12.47 s`** | **`6.5x`** |
| Run D | Total | `124.28 s` | **`17.54 s`** | **`7.1x` (`-106.7 s`)** |
| Run E / F (with `--preview`, `Taeh3Decoder` cached) | Total (cold / warm previewer) | — | `24.17 s` / `22.36 s` | `0.19 s` / `0.42 s` keyframe; `2.30 s` / `2.11 s` encode -> sampling |
| Owner case (`368p` img 1 -> `480p` img 2 -> `480p` img 3, same prompt, `--preview`) | Run 2 / Run 3 (`480x832`, new image) | `124.28 s` (cold Run 4: `119 s` + reloads) | **`17.94 s` / `17.16 s`** | `0.28 s` / `0.22 s` keyframe; `Using cached prompt conditioning` (`0 s` encoder, `0 s` H3 reload, `0.18 s` / `0.15 s` -> sampling) |

## Implemented Fixes
- **Preview 1/4-width strip ([StrictGen.shell.html](StrictGen.shell.html))**: removed `state.runFrames` (`previewFrames` `32` vs backend `8` skew when a browser tab / UI stayed open across `VideoPreviewer.Frames` changes, which cropped each preview tile to `60/240 = 1/4` width while `#overlay` stayed full width). `showStrip` now derives `frames` directly from `(image.naturalWidth / image.naturalHeight) / (width / height)`, and `state.runSize` clears when idle. Restarting/refreshing recovered old `32`-frame tabs; deriving from the strip prevents skew without restart.
- **Prompt cache by prompt text and encoder settings ([Video/H3Artifacts.strict](Video/H3Artifacts.strict))**: `H3Artifacts.Cache` (`Pictures`) keys I2V contexts on `(textEncoder, image_slot_index, --vision, snapped_size_when_vision_off, prompt)` instead of the individual image file path/byte length/aspect `Mark`, so unchanged prompts hit `Using cached prompt conditioning` across new input images and `368p -> 480p` resolution switches without reloading `Qwen3-VL` or freeing `H3`.
- **Resident model caching ([Video/H3Caches.strict](Video/H3Caches.strict), [Video/H3Resident.strict](Video/H3Resident.strict), [Video/H3Batch.strict](Video/H3Batch.strict), [H3/VideoPreviewer.strict](H3/VideoPreviewer.strict))**: kept `VideoVaeEncoder` (`1.07 GB`), `QwenVision` (`0.75 GB`), and `Taeh3Decoder` cached in `H3Resident`.
- **Accurate RAM accounting & residency ([Video/H3Resident.strict](Video/H3Resident.strict), [Video/H3Served.strict](Video/H3Served.strict))**: `EncoderRoom` uses `1.0x` safetensors size (`15.7 GB`) instead of `1.6x` (`25.12 GB`) for `Qwen3-VL NVFP4`, and `H3Served.Context` no longer demands an extra `File(Checkpoint).Length` (`21.1 GB`) free headroom when `H3` is already loaded. Keeps both `H3` and `Qwen3` resident in system RAM across runs and only calls `GpuMemory.Evict` on tight/large/`samplers.Length is 0` transitions, cutting reload/freeing/eviction gaps while keeping sampling fast.
