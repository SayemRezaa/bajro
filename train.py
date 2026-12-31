"""Train on 2023, pick the best version and the alarm level on 2024. Never touches 2025 or 2026."""
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from bajro.dataset import answer, clear_now, load, question, usable
from bajro.model import StormNet

torch.manual_seed(0)
rng = np.random.default_rng(0)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def batch(frames, idx):
    q = np.stack([question(frames, i) for i in idx])
    a = np.stack([answer(frames, i) for i in idx]).astype(np.float32)
    m = np.stack([clear_now(frames, i) for i in idx])[:, None].astype(np.float32)
    return [torch.from_numpy(z.copy()) for z in (q, a, m)]


if __name__ == "__main__":
    train, _ = load(2023)
    val, _ = load(2024)
    train_i, val_i = usable(train), usable(val)[::12]
    print("training moments:", len(train_i), "validation moments:", len(val_i), flush=True)
    net = StormNet()
    print("parameters:", sum(p.numel() for p in net.parameters()))
    steps = EPOCHS * (len(train_i) // 16)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best = 0
    for epoch in range(EPOCHS):
        net.train()
        t0, total = time.time(), 0
        order = rng.permutation(train_i)
        for k in range(len(train_i) // 16):
            q, a, m = batch(train, order[k * 16:k * 16 + 16])
            loss = (loss_fn(net(q), a) * m).sum() / (3 * m.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            total += loss.item()
        net.eval()
        p, y = [], []
        with torch.no_grad():
            for k in range(0, len(val_i), 32):
                q, a, m = batch(val, val_i[k:k + 32])
                keep = m[:, 0] > 0
                p.append(net(q)[:, 2][keep][::7].numpy())
                y.append(a[:, 2][keep][::7].numpy())
        score = average_precision_score(np.concatenate(y), np.concatenate(p))
        print(f"epoch {epoch + 1}: loss {total / (k + 1):.4f}  2024 score {score:.3f}  {time.time() - t0:.0f}s", flush=True)
        if score > best:
            best = score
            torch.save(net.state_dict(), "bajro/stormnet.pt")
