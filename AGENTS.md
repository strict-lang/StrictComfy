Read and follow [../Strict/AGENTS.md](../Strict/AGENTS.md) before starting.
Never force push, expose secrets or copy, clone or junction a repository.
Leave sibling repositories and other sessions' edits untouched.
Release or install only after all tests and checks pass. Never drop tests or raise limits.

- Check nvidia-smi and available RAM before loading a model. AiServer has 24 GB of VRAM. The owner's RTX 3080 has 10 GB.
- Leave at least 0.5 GB of VRAM free. Never overlap Moss or H3 runs.
- Respect memory checks. Stop only your own backend.
- See [Development](Development.md) for backend lifetime and the ComfyUI Python environment.
