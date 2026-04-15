from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_loader import MMDataset


class Stacked4ModalityDataset(Dataset):
    """Stack ecg/eda/fea/frame into a 4-channel tensor: [4, H, W]."""

    def __init__(self, base_dataset: MMDataset, img_size: int = 224, normalize: bool = True):
        self.base = base_dataset
        self.img_size = img_size
        self.normalize = normalize

    def __len__(self):
        return len(self.base)

    def _resize_map(self, x_1hw: torch.Tensor) -> torch.Tensor:
        x = x_1hw.unsqueeze(0)  # [1, 1, H, W]
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return x.squeeze(0)

    def _zscore_per_channel(self, x_chw: torch.Tensor) -> torch.Tensor:
        c = x_chw.shape[0]
        x = x_chw.view(c, -1)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std
        return x.view_as(x_chw)

    def __getitem__(self, idx):
        sample = self.base[idx]

        phys = sample["phys"].float()            # [2, H, W]
        fea = sample["fea"].float()              # [18, 512]
        frame = sample["frame"].float()          # [3, H, W]

        ecg_map = self._resize_map(phys[0:1])
        eda_map = self._resize_map(phys[1:2])
        fea_map = self._resize_map(fea.unsqueeze(0))
        frame_gray = frame.mean(dim=0, keepdim=True)
        frame_map = self._resize_map(frame_gray)

        x = torch.cat([ecg_map, eda_map, fea_map, frame_map], dim=0)  # [4, S, S]
        if self.normalize:
            x = self._zscore_per_channel(x)

        return {
            "image": x,
            "label": sample["label"].long(),
            "id": sample["sample_id"],
        }


def build_stacked_loaders(cfg, num_workers=4, batch_size=32, img_size=224, normalize=True):
    cfg_local = deepcopy(cfg)
    cfg_local["frame_size"] = img_size

    base_train = MMDataset(cfg_local, mode="train")
    base_valid = MMDataset(cfg_local, mode="valid")
    base_test = MMDataset(cfg_local, mode="test")

    datasets = {
        "train": Stacked4ModalityDataset(base_train, img_size=img_size, normalize=normalize),
        "valid": Stacked4ModalityDataset(base_valid, img_size=img_size, normalize=normalize),
        "test": Stacked4ModalityDataset(base_test, img_size=img_size, normalize=normalize),
    }

    loaders = {}
    for split in ["train", "valid", "test"]:
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=(split == "train"),
        )
    return loaders
