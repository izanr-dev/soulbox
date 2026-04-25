"""Terminal chat loop — useful for debugging without the web UI.

    python chat.py
    python chat.py --session alice
"""
from __future__ import annotations
import sys

if sys.version_info < (3, 10):
    sys.exit(
        f"Python 3.10+ required (running {sys.version.split()[0]}).\n"
        "Recreate the venv:  rm -rf .venv && bash setup.sh"
    )

import argparse
from pathlib import Path

from soul.core.platform import Platform
from soul.llm.gemma_mlx import GemmaMLXAdapter
from soul.memory.conversation import ConversationMemory
from soul.memory.persona import PersonaMemory
from soul.memory.self_memory import PersonaMode, SelfMemory
from soul.storage import SessionStorage


def bootstrap_character(storage: SessionStorage):
    existing = storage.load_persona()
    if existing is not None:
        convo = storage.load_conversation(existing.id)
        return existing, convo

    print("\nNo character in this session yet. Let's build one.\n")
    name = input("Character name: ").strip() or "Kai"
    character = input(f"Describe {name} in one or two sentences: ").strip()
    backstory = input("A small backstory detail (optional): ").strip()
    style = input("How do they speak (e.g. 'dry, witty, curious'): ").strip()

    persona = PersonaMemory(
        self_mem=SelfMemory(
            name=name,
            character=character,
            style=style,
            backstory=backstory,
            mode=PersonaMode.CRAFTED,
        )
    )
    convo = ConversationMemory(persona_id=persona.id)
    storage.save_persona(persona)
    storage.save_conversation(convo)
    return persona, convo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="default")
    parser.add_argument("--model", default="mlx-community/gemma-3-4b-it-4bit")
    parser.add_argument("--show-memory", action="store_true")
    args = parser.parse_args()

    storage = SessionStorage(Path(__file__).resolve().parent / "data" / args.session)
    persona, conversation = bootstrap_character(storage)

    print(f"\nLoading {args.model} via MLX (first run downloads weights)...\n")
    llm = GemmaMLXAdapter(model_name=args.model)
    platform = Platform(llm, persona, conversation, storage)

    print(f"You're talking to {persona.self_mem.name}. (/quit, /memory)\n")
    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/memory":
            print(persona.model_dump_json(indent=2))
            continue

        print(f"{persona.self_mem.name.lower()} > ", end="", flush=True)
        for chunk in platform.stream_message(user):
            print(chunk, end="", flush=True)
        print()

        if args.show_memory:
            um = persona.user_mem
            print(f"   [memory: {len(um.traits)} traits, "
                  f"{len(um.inside_jokes)} inside jokes, "
                  f"{len(um.shared_events)} shared events]")

    print(f"\nSession saved to {storage.root}")


if __name__ == "__main__":
    main()
