"""Train a listwise sentence reranker. RAGBench never enters this process."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(42)
parser = argparse.ArgumentParser()
parser.add_argument("features", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = torch.from_numpy(np.fromfile(args.features, dtype="<f4").reshape(-1, 268))
assert len(raw) == 130319, "Expected all questions in SQuAD 2.0 training"
article, impossible, counts, gold = raw[:, :4].T.long()
x = raw[:, 4:].view(-1, 12, 22)
# Every tenth article, including all of its paragraphs, stays out of fitting.
holdout = article % 10 == 0
eligible = ((gold >= 0) | (impossible == 1)) & (counts > 0)
train = torch.where(~holdout & eligible)[0]
validation = torch.where(holdout & eligible)[0]
calibrate = torch.where(holdout & (impossible == 0))[0]
target = gold.masked_fill(gold < 0, 12)
mask = torch.arange(12)[None, :] >= counts[:, None]
model = nn.Sequential(
    nn.Linear(22, 32), nn.ReLU(), nn.Linear(32, 12), nn.ReLU(), nn.Linear(12, 1)
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
criterion = nn.CrossEntropyLoss()


def logits(batch):
    scores = model(x[batch]).squeeze(-1).masked_fill(mask[batch], -1e5)
    # A fixed zero logit stands for no supporting sentence.
    return nn.functional.pad(scores, (0, 1))


best_loss = float("inf")
history = []
for epoch in range(1, 11):
    for batch in train[torch.randperm(len(train))].split(512):
        loss = criterion(logits(batch), target[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        val = torch.cat([logits(b) for b in validation.split(512)])
        value = criterion(val, target[validation]).item()
        history.append(value)
        print(f"Epoch {epoch}, validation CE {value:.5f}", flush=True)
        if value < best_loss:
            best_loss = value
            best_epoch = epoch
            state = copy.deepcopy(model.state_dict())

model.load_state_dict(state)
with torch.no_grad():
    # Aim for 95% coverage on answerable calibration questions. Calibrate
    # before examining either the SQuAD development data or RAGBench.
    scores = torch.cat([logits(b)[:, :12].amax(1) for b in calibrate.split(512)])
    # Questions with no candidate necessarily abstain. Target 95% conditional coverage.
    scores = scores[scores > -1e4]
    threshold = torch.quantile(scores, 0.05).item()
    assert threshold > -1e4
    layers = [
        dict(weight=m.weight.tolist(), bias=m.bias.tolist())
        for m in model
        if isinstance(m, nn.Linear)
    ]
    # A numerical reference to test inference parity without exporting any text.
    fixture = torch.linspace(0, 1, 22)
    probe = model(fixture).item()
result = dict(
    architecture=[22, 32, 12, 1],
    train=len(train),
    validation=len(validation),
    calibration_answerable=len(calibrate), calibration_candidates=len(scores),
    best_epoch=best_epoch,
    validation_ce=history,
    threshold=threshold,
    probe=probe,
    layers=layers,
)
print({k: v for k, v in result.items() if k != "layers"})
args.output.write_text(
    "const ragWeights=" + json.dumps(result, separators=(",", ":")) + ";\n"
)
