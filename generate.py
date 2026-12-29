import argparse
from functools import lru_cache
from pathlib import Path

import torch
from language import SEEDS, encode, vote, words
from models import Reply, TextCNN


@lru_cache(maxsize=1)
def load():
    saved = torch.load(
        Path(__file__).with_name("verse.pt"), weights_only=True, map_location="cpu"
    )
    lex = saved["lex"]
    cnn, seq = TextCNN(len(lex)), Reply(len(lex))
    cnn.load_state_dict(saved["cnn"])
    seq.load_state_dict(saved["seq"])
    return lex, cnn.eval(), seq.eval()


@torch.inference_mode()
def run(
    prompt: str = "a quiet clock forgets the hour",
    temperature: float = 0.9,
    seed: int = 7,
):
    tokens = words(prompt)
    if (
        not 1 <= len(tokens) <= 12
        or not 0.1 <= temperature <= 2
        or not 0 <= seed < 100000
    ):
        raise ValueError("Use 1–12 words, temperature 0.1–2 and seed 0–99999")
    lex, cnn, seq = load()
    encoded = encode([prompt], lex, 12)
    if not (encoded >= 4).any():
        raise ValueError("No known words. Try a phrase from verse.txt.")
    scores = cnn(encode([prompt], lex, 24))[0].softmax(0).tolist()
    state = seq.context(encoded)
    rng = torch.Generator().manual_seed(seed)
    token = torch.tensor([[2]])
    reply = []
    for i in range(12):
        out, state = seq.decoder(seq.embed(token), state)
        logits = seq.head(out)[0, 0] / temperature
        logits[: 3 if i else 4] = -torch.inf
        token = torch.multinomial(logits.softmax(0), 1, generator=rng).reshape(1, 1)
        if token.item() == 3:
            break
        reply.append(lex[token.item()])
    label = vote(prompt)
    return {
        "mood": dict(zip(SEEDS, scores)),
        "vote": list(SEEDS)[label] if label is not None else "abstain",
        "unknown": [w for w in tokens if w not in lex],
        "reply": " ".join(reply),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="a quiet clock forgets the hour")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=7)
    print(run(**vars(parser.parse_args())))
