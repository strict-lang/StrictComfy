# StrictComfy development

## Moss settings

`quality`:

| Preset | Steps | What it does |
|---|---|---|
| `best` (default) | 8 | every step computed, with the turbo LoRA; the same images as ComfyUI, sampled faster |
| `best25steps`, `best50steps` | 25, 50 | without the turbo LoRA, cfg 2, for workflows that keep their high step count |
| `fast`, `faster` | 8 | some steps are forecast instead of computed (5 or 4 of 8 evaluated) |
| `fastest` | 4 | 4 turbo steps, 3 evaluated |
| `fastest2steps` | 2 | 2 turbo steps, softer, about half the images usable |
| `custom` | your own | the node's `steps`, `cfg` and `spectrum` inputs |

Turbo LoRA: 8 steps or fewer need one. Save lodestones' [DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd/blob/main/lora.safetensors) as `dmd_turbo_lora.safetensors` in `models/loras/moss`. For 4 steps or fewer, akhaliq's [4-step LoRA](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps/resolve/main/moss_image_sft_4step_v2.0.safetensors) in the same folder gives better images. With `turbo` set to `auto` the node adds them itself and leaves them out when a LoraLoader or the checkpoint already has one; set `turbo` to `off` for checkpoints with another turbo LoRA baked in.

Other inputs: `lora_mode` (`merged`: the LoRAs are merged into a cached int8 model, the first run with new LoRAs takes a few seconds longer and later runs load faster; `runtime`: floating adapters) and `skip` (layers that every other evaluated step reuses, faster, changes the result).

The model stays loaded between runs until you change the model or its LoRAs.

## H3 settings

Models, in ComfyUI's `models` folder (ComfyUI's template Templates, Video, MiniMax H3 Text to Video downloads the first four):

| File | Used for |
|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | the H3 model |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | turbo LoRA of `best`, `fast` and `faster` |
| `loras/minimax_h3_turbo_v4_step600_ema.safetensors` (optional, recommended) | used instead of the template's turbo LoRA when it is there, it gives the best quality |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | video decoder |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | audio decoder |
| `loras/h3/minimax_h3_taomate_3step_lora_avg_rank_19_bf16.safetensors` | TaoMate LoRA of `fastest4steps` and `fastest2steps` |
| `vae_approx/taeh3.safetensors` (optional) | a preview of every step in the node, so a bad video can be cancelled early |

`quality`:

| Preset | Steps | What it does |
|---|---|---|
| `best` | 8 | with the turbo LoRA, the same quality as ComfyUI, sampled faster |
| `fast` (default) | 8 | `best` with routed attention, close to `best` |
| `faster` | 8 | `fast` with forecast steps (5 of 8 evaluated) |
| `fastest4steps` | 4 | the TaoMate LoRA, not recommended for fast motion or detailed prompts |
| `fastest2steps` | 2 | the TaoMate LoRA, lowest quality, for previews |

Turbo LoRA: the node and H3Video choose it the same way. `best`, `fast` and `faster` use `minimax_h3_turbo_v4_step600_ema.safetensors` when it is in `models/loras` (or `models/loras/h3`), else the 8 step turbo LoRA of ComfyUI's template. Any other turbo LoRA is your choice: load it with a LoraLoader (on the command line `--lora`). The preset's LoRA is left out when a LoraLoader on the `model` input already has one of the two or the checkpoint name says one is merged in (turbo, dmd, 8step, 4step, hyperflow, distill or lightx2v). The fastest presets use a LoRA named turbo, 8step or taomate instead of TaoMate when you give one.

Other inputs: `skip` (blocks that every other evaluated step reuses, default `5:45`, wider spans are faster and change the result more), `sampler_name` and `scheduler` (default `euler` and `simple`), and an optional `model` input (Load Diffusion Model, with LoraLoaderModelOnly if you like) that replaces the preset's checkpoint.

## Model sources

The exact files the programs and `benchmarks.md` use, read on 30 December 2026. Size and SHA-256 are the ones of the source page, the files were checked against them. No file needs a licence to be accepted for the download.

| File in `models` | Source | Bytes | SHA-256 |
|---|---|---|---|
| `vae_approx/taef2.safetensors` | [madebyollin/taef2](https://huggingface.co/madebyollin/taef2) | 10723524 | `701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a` |
| `vae_approx/taeh3.safetensors` | [madebyollin/taehv](https://github.com/madebyollin/taehv) (`safetensors`) | 22709752 | `4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13` |
| `vae/flux2-vae.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | 336211292 | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | 605254808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| `vae/minimax_h3_image_vae_fp16.safetensors` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | 1168505312 | `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af` |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | 2811065184 | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` |
| `diffusion_models/moss-image-sft-dit-int8-convrot.safetensors` | [Abiray/MOSS-Image-SFT-INT8-convrot](https://huggingface.co/Abiray/MOSS-Image-SFT-INT8-convrot) | 5413723736 | `2191eebd9d7172f51df4427282773915dc6b1cc0193a563c96855f87d9ecaaae` |
| `text_encoders/qwen3.5_9b_int8_convrot.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | 9748121532 | `32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | 15687142551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | 20970379616 | `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a` |
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | 20979314802 | `83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622` |

`moss_image_sft_int8_convrot.safetensors` of Comfy-Org/MOSS-Image is another file than `moss-image-sft-dit-int8-convrot.safetensors`, with a slightly different size. `minimax_h3_video_vae_int8_convrot.safetensors` of Kijai and the smaller `taeh3.safetensors` (9.8 MB) are other files with the same name.

Tested with ComfyUI portable `v0.50.0` for NVIDIA ([release](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.50.0)), SHA-256 of the archive `ee186ed7678eba4ce4afde6c1d4c0ff8eff708043fa7bf926c2bdb28e7b59f1d`.

## Command line

The programs in `Release/Windows` (on Linux `Release/Linux`, without `.exe`) run without ComfyUI. They read the prompt from `prompt.txt` in the current folder and the models from your ComfyUI `models` folder (`--models` names another one). `--help` lists every option of each.

```
MossImage.exe --count 4
MossImage.exe --workflow my_moss_workflow.json
H3Video.exe --quality faster --image first.jpg
H3Image.exe --prompt "a red fox in fresh snow at sunrise, photo"
H3Image.exe --image taxi.png --prompt "Replace the taxi in <Picture 1> with a pink ice-cream truck"
StrictGen.exe
```

**MossImage** makes Moss images with the same presets as the node. `--workflow` takes the model, LoRAs, prompt, size, seed and steps from a workflow saved in ComfyUI.

**H3Video** makes H3 videos with sound: text to video, image to video with `--image` (and `--last_image`), and with `--video` it continues an mp4. Useful options:

- `--vae taeh3.safetensors` (madebyollin's TAEHV for H3 in `models/vae_approx`) decodes a draft video much faster and visibly softer, mainly for previews with the fastest presets.
- `--upscale` scales every finished video up 2x with NVIDIA RTX Video Super Resolution, like 360p to 720p. It needs an RTX card and `nvidia-vfx` in ComfyUI's Python (installed by [ComfyUI_Nvidia_VFX_Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes), or `python -m pip install nvidia-vfx`). `RtxVideo.py` runs with that Python as a hidden helper that keeps its model loaded and ends with the H3Video backend or after 15 idle minutes.
- `--no_turbo` never adds the turbo or TaoMate LoRA, for models with one merged in.
- `--commands commands.txt` makes the videos of every line of that file, loading the models once.

**H3Image** makes images with MiniMax H3 Image and with `--image` edits that image: the prompt is the edit instruction and can call the image `<Picture 1>`. It needs `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` and `vae/minimax_h3_image_vae_fp16.safetensors` of ComfyUI's H3 Image templates and the same text encoder as H3Video. The default is 6 steps at 2048x2048, or the edited image's size with its short side between 1024 and 2048; `--width`, `--height`, `--steps`, `--count`, `--seed` and `--lora` change that. `--vae` picks the decoder: the H3 Image VAE (default), `p-h3-image_vae_int8_convrot.safetensors` (cleaner faces, slower) or `taeh3.safetensors` (draft). Images are saved as .jpg unless `--output` ends with .png.

**StrictGen** serves a local browser page (`http://localhost:8001`, `--port` changes it) for Moss Image, H3 Video, H3 Video Extend, H3 Image to Video and H3 Image, with live step previews, time and token budget estimates, a run queue and automatic discovery of other StrictGen PCs on the local network. `StrictGen.exe stop` ends it and the running backends.

### Backends and memory

MossImage, H3Video and H3Image start a backend in the background the first time. It keeps the text encoder, the model and the decoders loaded, so the next run skips loading them, and it keeps prompts it has already encoded. The backend holds its RAM and VRAM between runs and ends after 15 minutes without a run or when RAM runs low; on a machine with too little RAM to keep everything, runs load the models themselves. H3Video and H3Image keep the text encoder next to the H3 model only if 20 GB of RAM stay free with both loaded (`Backend.KeptFree`). Otherwise a new prompt frees H3, encodes in a process of its own and loads H3 again. `--local` runs without the backend, `MossImage.exe stop`, `H3Video.exe stop` and `H3Image.exe stop` end it.

Before loading models, each program checks that the RAM and VRAM it needs are free (at most half the RAM and three quarters of the VRAM of the machine). If the machine has them but other programs hold them, the run stops right away and lists those programs, our own backends with the command that frees them. `--force` (or `STRICT_FORCE=1`) runs anyway, which is very slow or fails while the others hold the memory.

## Building from source

With [Strict](https://github.com/strict-lang/Strict) on the PATH, in this folder:

```
strict build MossImage windows
strict build H3Video windows
strict build H3Image windows
strict build StrictGen windows
```

and the same with `linux` for the Linux programs. When distributing the dashboard, `StrictGen.shell.html` is copied beside the executable automatically (or place `StrictGen.shell.html` beside it). The programs are in this folder, the types they use in the packages `Shared`, `Moss`, `H3`, `Video` and `Image` ([package layout](#packages)).

Tests: `python test_generate.py` with ComfyUI's Python, `strict test MossImage.strict`, `strict check .`

## Packages

Every folder with `.strict` files is a package. Types are found across all folders of the project, tests and native tests run from this folder (fixture paths like `tinymodels/tinyh3.safetensors` stay as they are).

Each package may only use the packages listed before it, never the ones after it, and never the programs in the main folder:

| Folder | Purpose | May use |
|---|---|---|
| `Shared` | ComfyUI workflow graphs, samplers and solvers, model file lookup, resident backends, prompt batches, the Flux 2 and TAE decoders, local HTTP helpers, tensor helpers | Strict base packages |
| `Moss` | Moss image model: transformer, text encoder blocks, LoRAs, sampling, spectrum, options, resident backend | `Shared` |
| `H3` | H3 model shared by video and image: transformer blocks, layout, rope, spectrum and spans, video and audio VAEs, frames, extend clips | `Shared`, `Moss` |
| `Video` | H3 video pipeline: options, files, text encoder, batches, commands, estimates, resident backend, client and server | `Shared`, `Moss`, `H3` |
| `Image` | H3 Image: image model and layout, image VAE, options, job, resident backend and server | `Shared`, `Moss`, `H3`, `Video` |
| main folder | programs with a Release build (`MossImage`, `H3Video`, `H3Image`, `StrictGen`, `MossWeb`), the StrictGen page and its parts, diagnostics | all |

The programs stay in the main folder: `strict build` puts `Release/` beside the program file, the ComfyUI nodes (`generate.py`) start `Release/Windows/*.exe` and StrictGen starts the backends beside itself. No folder is named like a program, `strict build H3Video` would build that folder instead.

## MossWeb on phones

- Phones and tablets with 8 GB of memory or less get `parts`: the text encoder runs block by block and Moss 7 blocks at a time, the weights of each part are freed after it. The results are the same numbers, each step reads Moss again (an Infinix with a Mali-G57 takes 30 s per step at 160 x 288).
- Before the first download `Content/MossWebCheck.js` calculates known numbers with every shader, once per browser and graphics chip (`?check` repeats it). A wrong shader is replaced by a version without subgroups, without 16 bit floats or with workgroup memory of single numbers; if none is right, the page says so and downloads nothing. Its line in the log of the page can be copied into a report.
- If the page calls a good graphics card wrong after an update of Strict, the inputs of a shader changed: run `node MossWebCheckData.mjs` (its first lines say how) and build again.
- `MossWebPublish.ps1` puts the build of `strict build MossWeb.strict web` on the website: each version in a folder named by its content, packed with Brotli, the page last. With `-Target` another folder gets the same, serve that one to try the page: `Release/Web` has no pictures, because `WebContent.txt` keeps the runtime from loading all of `Content` before it starts. The list shows the small `-small.jpg` of each example.

## Caching

Keep preview dimensions in sync with the backend when a browser tab survives a rebuild.
H3Artifacts keys cached image contexts by encoder settings and image inputs.
When diagnosing a reload, check H3Resident and H3Served memory estimates before changing cache policy.
