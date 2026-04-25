# SoulCompiler

A small AI companion that has its own daily rhythm, remembers you, and texts first when the moment fits.

Runs locally on Apple Silicon via [MLX](https://github.com/ml-explore/mlx). No cloud calls.


---


## Requirements

- Mac with Apple Silicon (M1 / M2 / M3 / M4)

- Python 3.10+

- ~3 GB free disk for the model cache

- Internet on first run — the model is fetched once from Hugging Face


---


## Quick start

```bash
bash setup.sh
source .venv/bin/activate
python serve.py
```

Then open **http://127.0.0.1:8000**.


---


## Terminal alternative

```bash
python chat.py
```

Same engine, plain CLI.


---


## Project layout

```
soul/       Python package — agents, memory, presence, LLM adapter, API
web/        Single-page UI served at /
docs/       Architecture diagrams (open in a browser)
branding/   Logo and brand sheet
```
