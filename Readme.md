# StrictComfy

StrictComfy runs native [Strict](https://github.com/strict-lang/Strict) samplers on NVIDIA GPUs.
Find all three nodes under `sampling/strict` in ComfyUI.

- **Strict Moss Sampler** produces images. Fast presets trade quality for speed.
- **Strict H3 Sampler** produces video with sound.
- **Strict H3 Sampler (Latent)** returns latents for a separate decoding step.

## Requirements

- Windows or Linux, 64 bit
- An NVIDIA GPU, RTX 20 series or newer, with a current driver
- ComfyUI with the models of its Moss and MiniMax H3 templates
- Memory for H3: fastest with 32 GB of VRAM, fast with 24 GB of VRAM plus 30 GB of RAM. With less VRAM it still runs, clearly slower, and may need more RAM (40-50 GB) to swap; a 10 GB RTX 3080 works. int4 or GGUF models run on really low VRAM cards, but much slower and at lower quality. See the measured memory below.

### Measured memory

What each program really held on an RTX 4090 with 128 GB of RAM (Strict `4c2c072f`, December 2026). The card's own memory comes on top. Windows and other programs need their share too.

| Program | Run | RAM | VRAM |
|---|---|---|---|
| MossImage | `704x1280`, `--local` | 9 GB | 11 GB |
| MossImage | `704x1280`, backend that stays loaded | 23 GB | 20 GB |
| H3Image | `1024x1024`, new prompts | 25 GB | 22 GB |
| H3Video | `480x832`, 124 frames, new prompts | 29 GB | 22 GB |

With about 75 GB of free RAM or more, H3Image and H3Video keep the text encoder loaded too and hold about 45 GB or more. New prompts then start faster. They always aim to leave 20 GB free. Smaller cards were not measured, they swap more to RAM.

## Install

In ComfyUI-Manager search for **StrictComfy**, install it and restart ComfyUI. This puts a clone of this repository into `ComfyUI/custom_nodes`; you can also clone it there yourself.

## Strict Moss Sampler

Use it instead of the KSampler of a Moss image workflow:

| Node | Setting |
|---|---|
| Load Diffusion Model | any Moss checkpoint, like `moss-image-sft-dit-int8-convrot.safetensors` |
| LoraLoaderModelOnly (optional) | style LoRAs, chain several for a stack |
| Load CLIP | `qwen3.5_9b_int8_convrot.safetensors`, type `moss_image` |
| CLIP Text Encode | the prompt, into `positive` |
| Empty Flux 2 Latent | width, height, batch size |
| Load VAE | `flux2-vae.safetensors`; `taef.safetensors` also works and decodes much faster with slightly lower quality |
| **Strict Moss Sampler** | `quality`, `seed` |
| Save Image | the `IMAGE` output |

## Strict H3 Sampler

It replaces the sampler nodes and both VAE decodes of an H3 image to video workflow:

| Node | Setting |
|---|---|
| Load CLIP | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, type `minimax` |
| Load VAE | `minimax_h3_video_vae_int8_convrot.safetensors` |
| MiniMax H3 Image to Video | prompt, width, height, length, optional first and last frame |
| **Strict H3 Sampler** | `positive` and `latent` of MiniMax H3 Image to Video, `quality`, `seed` |
| Create Video + Save Video | the images at 24 fps with the audio |

See [Development](Development.md) for model files, presets, command lines and builds.
The [benchmarks](benchmarks.md) compare cold and warm runs.
