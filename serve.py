"""Run the SoulCompiler API + web UI.

    python serve.py                       # default session, default model
    python serve.py --session alice       # named session (separate saved state)
    python serve.py --model <mlx-repo>    # override the Gemma model
"""
from __future__ import annotations
import sys

if sys.version_info < (3, 10):
    sys.exit(
        f"Python 3.10+ required (running {sys.version.split()[0]}).\n"
        "Your venv was built with an older Python. Recreate it:\n"
        "    rm -rf .venv && bash setup.sh"
    )

import argparse

import uvicorn

from soul.api.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="default")
    parser.add_argument("--model", default=None, help="MLX model repo id (Gemma variant)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(session=args.session, model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
