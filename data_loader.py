import logging
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

__all__ = ["MMDataLoader"]
logger = logging.getLogger("EMOE")


class MMDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.mode = mode
        self.args = args
        if args["dataset_name"] != "emo_data":
            raise ValueError("This project only supports dataset_name='emo_data'.")
        self._init_emo_data()

    def _init_emo_data(self):
        ex_to_labels = {
            "ex1": [1, 2, 0, 6, 6, 2, 0, 5, 1, 1, 0, 5, 2],
            "ex2": [6, 2, 4, 0, 3, 2, 0, 6, 6, 0, 2, 4, 3],
            "ex3": [1, 3, 5, 4, 6, 6, 4, 5, 3, 1, 1, 3, 5, 6, 4],
            "ex4": [5, 2, 4, 3, 1, 1, 3, 4, 5, 5, 2, 4, 3],
        }

        ratios = self.args.get("emo_split_ratio", {"train": 0.8, "valid": 0.0, "test": 0.2})
        split_by_subject = bool(self.args.get("emo_split_by_subject", False))
        
        data_root = Path(self.args.get("featurePath", "../emo_data"))
        frame_size = int(self.args.get("frame_size", 112))
        split_seed = int(self.args.get("seed", 1111))

        subject_dirs = sorted([p for p in data_root.iterdir() if p.is_dir()], key=lambda p: p.name)
        if len(subject_dirs) == 0:
            self.samples = []
            self.frame_size = frame_size
            self.targets = np.array([], dtype=np.int64)
            logger.info(f"{self.mode} samples: 0 (no subject found under {data_root})")
            return

        samples_all = []
        for subject_dir in subject_dirs:
            subject_name = subject_dir.name
            for ex in sorted(ex_to_labels.keys()):
                ex_dir = subject_dir / ex
                if not ex_dir.exists():
                    continue
                seg_dirs = sorted((ex_dir / "ecg").glob("*"), key=lambda p: int(p.name))
                for seg_dir in seg_dirs:
                    seg_id = int(seg_dir.name)
                    if seg_id >= len(ex_to_labels[ex]):
                        continue
                    modality_sets = []
                    for mod, ext in [("ecg", ".npy"), ("eda", ".npy"), ("fea", ".npy"), ("frame", ".jpg")]:
                        mod_dir = ex_dir / mod / seg_dir.name
                        ids = {p.stem for p in mod_dir.glob(f"*{ext}")}
                        modality_sets.append(ids)
                    common_ids = set.intersection(*modality_sets) if modality_sets else set()
                    for sid in sorted(common_ids, key=lambda x: int(x)):
                        samples_all.append(
                            {
                                "id": f"{subject_name}_{ex}_{seg_id}_{sid}",
                                "subject": subject_name,
                                "label": ex_to_labels[ex][seg_id],
                                "ecg_path": ex_dir / "ecg" / seg_dir.name / f"{sid}.npy",
                                "eda_path": ex_dir / "eda" / seg_dir.name / f"{sid}.npy",
                                "fea_path": ex_dir / "fea" / seg_dir.name / f"{sid}.npy",
                                "frame_path": ex_dir / "frame" / seg_dir.name / f"{sid}.jpg",
                            }
                        )

        

        def split_list_by_ratio(items, ratio_cfg, seed):
            items = list(items)
            rnd = random.Random(seed)
            rnd.shuffle(items)
            n = len(items)
            n_train = int(n * float(ratio_cfg.get("train", 0.8)))
            n_train = max(0, min(n_train, n))
            return {
                "train": items[:n_train],
                "valid": items[n_train:],  # temp placeholder; overwritten below
                "test": items[n_train:],
            }

        if split_by_subject:
            subjects = sorted({x["subject"] for x in samples_all})
            
            subject_split = split_list_by_ratio(subjects, ratios, split_seed)
            subj_train = set(subject_split["train"])
            subj_valid = set(subject_split["valid"])
            subj_test = set(subject_split["test"])
            split_samples = {
                "train": [x for x in samples_all if x["subject"] in subj_train],
                "valid": [x for x in samples_all if x["subject"] in subj_valid],
                "test": [x for x in samples_all if x["subject"] in subj_test],
            }
        else:
            split_samples = split_list_by_ratio(samples_all, ratios, split_seed)

    

        samples = split_samples.get(self.mode, [])
        if self.mode == "train":
            rnd = random.Random(split_seed)
            rnd.shuffle(samples)

        self.samples = samples
        self.frame_size = frame_size
        self.targets = np.array([x["label"] for x in samples], dtype=np.int64)
        logger.info(
            f"{self.mode} samples: {len(self.samples)} | split_by_subject={split_by_subject} "
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        ecg = np.load(sample["ecg_path"]).astype(np.float32)
        eda = np.load(sample["eda_path"]).astype(np.float32)
        phys = np.stack([ecg, eda], axis=0)  # [2, H, W]

        fea = np.load(sample["fea_path"]).astype(np.float32).T  # [18, 512]

        with Image.open(sample["frame_path"]) as img:
            img = img.convert("RGB").resize((self.frame_size, self.frame_size))
            frame = np.asarray(img, dtype=np.float32) / 255.0
        frame = np.transpose(frame, (2, 0, 1))  # [3, H, W]

        return {
            "sample_id": sample["id"],
            "fea": torch.from_numpy(fea),
            "phys": torch.from_numpy(phys),
            "frame": torch.from_numpy(frame),
            "index": index,
            "id": sample["id"],
            "label": torch.tensor(sample["label"], dtype=torch.long),
        }


def MMDataLoader(args, num_workers):
    datasets = {
        "train": MMDataset(args, mode="train"),
        "valid": MMDataset(args, mode="valid"),
        "test": MMDataset(args, mode="test"),
    }
    return {
        ds: DataLoader(
            datasets[ds],
            batch_size=args["batch_size"],
            num_workers=num_workers,
            shuffle=(ds == "train"),
        )
        for ds in datasets.keys()
    }
