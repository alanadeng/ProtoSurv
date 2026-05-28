import torch
from torch.utils.data import Dataset

class MultiViewSurvivalDataset(Dataset):
    def __init__(self, X_groups, y, mask, time, event, ids=None):
        self.X_groups = X_groups
        self.y = y.astype("float32")
        self.mask = mask.astype("float32")
        self.time = time.astype("float32")
        self.event = event.astype("float32")
        self.ids = ids

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": {g: torch.tensor(X[idx], dtype=torch.float32) for g, X in self.X_groups.items()},
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
            "mask": torch.tensor(self.mask[idx], dtype=torch.float32),
            "time": torch.tensor(self.time[idx], dtype=torch.float32),
            "event": torch.tensor(self.event[idx], dtype=torch.float32),
        }
