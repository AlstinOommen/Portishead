"""Word IDs, weak supervision, and deterministic pairing of original lines."""

import re
from collections import Counter
from pathlib import Path

import torch

SEEDS = {
    "calm": "quiet calm still soft",
    "loss": "hollow miss empty lonely",
    "joy": "bright gold laugh warm",
    "tension": "sharp fear siren shake",
}
CUES = set(" ".join(SEEDS.values()).split())


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def vote(text):
    counts = Counter(words(text))
    totals = [sum(counts[w] for w in group.split()) for group in SEEDS.values()]
    if totals.count(max(totals)) != 1:
        return None
    return totals.index(max(totals))


def pairs():
    data = Path(__file__).with_name("verse.txt").read_text(encoding="utf8")
    rows = [line for line in data.splitlines() if not line.startswith("#")]
    fit, held = [], []
    for block in "\n".join(rows).strip().split("\n\n"):
        starts, ends = [part.splitlines() for part in block.split("\n/\n")]
        for i, a in enumerate(starts):
            for j, b in enumerate(ends):
                label = vote(a + " " + b)
                if label is not None:
                    (held if (j - i) % 5 == 0 else fit).append((a, b, label))
    return fit, held


def vocab(rows):
    return ["<pad>", "<unk>", "<go>", "<end>"] + sorted(
        {w for a, b, _ in rows for w in words(a + " " + b)}
    )


def encode(lines, lexicon, width):
    ids = {w: i for i, w in enumerate(lexicon)}
    return torch.tensor(
        [([ids.get(w, 1) for w in words(s)] + [0] * width)[:width] for s in lines]
    )
