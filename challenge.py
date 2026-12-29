"""Hold the sentence frame fixed and change only its label cue."""

import json
from pathlib import Path

import torch
from generate import load
from language import SEEDS, encode, vote

FRAMES = [
    "the {} train returns to the lake",
    "a {} lamp turns in the wind",
    "i hear a {} clock behind the door",
    "a {} boat slips beneath the bridge",
    "the {} radio fills the room",
    "a {} street forgets the rain",
]


@torch.inference_mode()
def evaluate():
    lex, cnn, _ = load()
    lines = [
        s.format(w) for s in FRAMES for w in ("quiet", "hollow", "bright", "sharp")
    ]
    predictions = cnn(encode(lines, lex, 24)).argmax(1).tolist()
    labels = [vote(s) for s in lines]
    names = list(SEEDS)
    return {
        "correct": sum(a == b for a, b in zip(labels, predictions)),
        "total": len(lines),
        "cases": [
            [s, names[y], names[p]] for s, y, p in zip(lines, labels, predictions)
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    Path("challenge.json").write_text(json.dumps(evaluate(), indent=2))
