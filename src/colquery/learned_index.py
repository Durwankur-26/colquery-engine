import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class LearnedIndexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_learned_index(h5_path: str, epochs: int = 15, lr: float = 1e-2) -> dict:
    torch.manual_seed(42)
    with h5py.File(h5_path, "r") as hf:
        keys = hf["sorted_records"]["key"][:]

    n = len(keys)
    k_min = float(keys[0])
    k_max = float(keys[-1])
    k_norm = ((keys.astype(np.float32) - k_min) / max(k_max - k_min, 1.0))[:, None]
    cdf = (np.arange(n, dtype=np.float32) / max(n - 1, 1))

    step = max(1, n // 20000)
    x_tr = torch.tensor(k_norm[::step])
    y_tr = torch.tensor(cdf[::step])
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=256, shuffle=True)

    model = LearnedIndexNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_cdf = model(torch.tensor(k_norm)).numpy()

    pred_pos = np.clip((pred_cdf * (n - 1)).astype(np.int64), 0, n - 1)
    true_pos = np.arange(n, dtype=np.int64)
    abs_err = np.abs(pred_pos - true_pos)

    return {
        "indexed_rows": int(n),
        "mean_pos_err": float(abs_err.mean()),
        "max_pos_err": int(abs_err.max()),
        "mean_err_pct": float(100.0 * abs_err.mean() / n),
    }