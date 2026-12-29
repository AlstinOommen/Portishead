import json
from pathlib import Path

import torch
from language import CUES, encode, pairs, vocab, words
from models import Reply, TextCNN
from torch.nn import functional as F


def batch(rows, lex):
    lines = [a + " " + b for a, b, _ in rows]
    hidden = [" ".join(w for w in words(s) if w not in CUES) for s in lines]
    source = encode([a for a, _, _ in rows], lex, 12)
    target = encode([b for _, b, _ in rows], lex, 12)
    lengths = target.ne(0).sum(1)
    target[torch.arange(len(rows)), lengths] = 3
    prefix = F.pad(target[:, :-1], (1, 0), value=2)
    return (
        encode(lines, lex, 24),
        encode(hidden, lex, 24),
        torch.tensor([y for _, _, y in rows]),
        source,
        prefix,
        target,
    )


def train():
    torch.manual_seed(51)
    torch.set_num_threads(2)
    fit, held = pairs()
    lex = vocab(fit)
    full, _, labels, x, prefix, y = batch(fit, lex)
    test, redacted, truth, a, b, c = batch(held, lex)
    cnn, seq = TextCNN(len(lex)), Reply(len(lex))
    opt = torch.optim.AdamW([*cnn.parameters(), *seq.parameters()], lr=0.004)

    def loss(logits, target):
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=0)

    report = {
        "train_pairs": len(fit),
        "held_pairs": len(held),
        "tokens": len(lex),
        "majority": truth.bincount().max().item() / len(held),
        "history": [],
    }
    for epoch in range(1, 46):
        for i in torch.randperm(len(fit)).split(32):
            cost = F.cross_entropy(cnn(full[i]), labels[i]) + loss(
                seq(x[i], prefix[i]), y[i]
            )
            opt.zero_grad()
            cost.backward()
            torch.nn.utils.clip_grad_norm_(seq.parameters(), 1.0)
            opt.step()
        if epoch % 5 == 0:
            with torch.no_grad():

                def accuracy(v):
                    return (cnn(v).argmax(1) == truth).float().mean().item()

                row = {
                    "epoch": epoch,
                    "full": accuracy(test),
                    "redacted": accuracy(redacted),
                    "reply_nats": loss(seq(a, b), c).item(),
                    "shuffled_nats": loss(seq(a.roll(20, 0), b), c).item(),
                }
                report["history"].append(row)
                print(row, flush=True)
    torch.save(
        {"lex": lex, "cnn": cnn.state_dict(), "seq": seq.state_dict()}, "verse.pt"
    )
    Path("results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
