import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 32, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(32, 24, k) for k in (2, 3, 4))
        self.head = nn.Linear(72, 4)

    def forward(self, x):
        z = self.embed(x).transpose(1, 2)
        return self.head(
            torch.cat([layer(z).relu().amax(-1) for layer in self.filters], 1)
        )


class Reply(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 32, padding_idx=0)
        self.encoder = nn.LSTM(32, 64, 2, batch_first=True)
        self.decoder = nn.LSTM(32, 64, 2, batch_first=True)
        self.head = nn.Linear(64, size)

    def context(self, x):
        lengths = x.ne(0).sum(1).clamp_min(1).cpu()
        packed = pack_padded_sequence(
            self.embed(x), lengths, batch_first=True, enforce_sorted=False
        )
        return self.encoder(packed)[1]

    def forward(self, x, prefix):
        outputs, _ = self.decoder(self.embed(prefix), self.context(x))
        return self.head(outputs)
