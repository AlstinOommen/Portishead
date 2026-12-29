"""Run from the repository root to redraw the recorded experiment."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

data = json.loads(Path("results.json").read_text())
history = data["history"]
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=7)
ax.set_axisbelow(True)
challenge = json.loads(Path("challenge.json").read_text())
ax.set_title("Agreement with seed-word labels", loc="left", pad=14, weight="bold")
values = [
    history[-1]["full"],
    history[-1]["redacted"],
    challenge["correct"] / challenge["total"],
    data["majority"],
]
bars = ax.barh(
    ["Held-out pairings", "Cue words removed", "New sentence frames", "Majority class"],
    values,
    color=["#422730", "#815760", "#aa4227", "#ada6a0"],
    height=0.56,
)
ax.invert_yaxis()
ax.set_xlim(0, 1.15)
ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=8)
ax.set_xticks([])
ax.set_xlabel("80 recombined pairs  /  24 challenge lines  /  four balanced labels")
fig.tight_layout()
fig.savefig("evaluation.png", dpi=150)
