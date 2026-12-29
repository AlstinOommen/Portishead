# Portishead

*Does the model recognize the mood, or the sentence it came from?*

Change **quiet** to **sharp** in “the quiet train returns to the lake”. The word-voting rule switches from calm to tension. The trained classifier calls both sentences calm.

![An original line, its sampled reply and four mood scores](demo.png)

This reconstruction uses [original writing](verse.txt). The name refers to the project. The corpus contains no band lyrics, recordings or pretrained embeddings.

## Two networks, two tasks

[language.py](language.py) lowercases words, preserves internal apostrophes and builds a 255-entry vocabulary including four special tokens. A vote counts mood cues for calm, loss, joy and tension. Ties and missing evidence abstain.

- **TextCNN** embeds the line into width 32 and scans windows of two, three and four words with 24 filters per width. Global maximum pooling keeps the strongest response from each filter. A linear head produces four scores. The scores are uncalibrated.
- **Reply** encodes a first line with a two-layer LSTM. Its final hidden and cell states initialize a separate two-layer decoder. During training the decoder receives the preceding true words. During generation it feeds back one sampled word at a time. Temperature changes sampling. The classifier's prediction is never passed to the decoder.

The architecture is in [models.py](models.py). The trained weights and vocabulary are in [verse.pt](verse.pt).

## Why the easy test is misleading

Each of four groups supplies ten first lines and ten replies. A fixed pairing rule reserves 80 of 400 combinations. Both sides still contain the same fragments. The classifier sees paired lines during training and evaluation. The interactive demo classifies the entered first line alone.

![Accuracy drops on unfamiliar sentence frames](evaluation.png)

The CNN matched all 80 held-out weak labels, even after removing the cue words. In a separate [challenge](challenge.json), six new sentence frames each receive four different cue words. Agreement falls to **11/24**. These are rule-derived labels, not human judgments of emotion. The challenge was added after seeing the easy result.

After 45 epochs, the teacher-forced reply loss was **0.504 nats per non-padding token**. Rotating the input batch by 20 rows to supply unrelated first lines raised it to **0.771**. The decoder uses context but can reproduce a line verbatim. [Training history](results.json) includes both measures.

## Run locally

The trained checkpoint is included. Tested on Windows with Python 3.12 and CPU PyTorch. From the repository folder in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe app.py --open
```

For subsequent runs, double-click **Launch.cmd**. Use the address printed by the terminal if your browser does not open. Stop with Ctrl+C. The interface calls a local Python process. No key or hosted inference is required.

## Reproduce the experiment

Use the environment above. Training replaces the local checkpoint and results. Keep a copy first if you want to compare runs. Floating-point results can vary with the CPU and library versions.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe challenge.py
.\.venv\Scripts\python.exe generate.py
.\.venv\Scripts\python.exe -m pip install matplotlib==3.8.4
.\.venv\Scripts\python.exe plot.py
```
