import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ..utils import dict_to_str, entropy_balance, uni_distill

logger = logging.getLogger("EMOE")


class EMOE:
    def __init__(self, args):
        if args.dataset_name != "emo_data":
            raise ValueError("Trainer only supports dataset_name='emo_data'.")
        self.args = args
        self.criterion = nn.CrossEntropyLoss()

    def _metrics(self, y_pred, y_true):
        pred = torch.argmax(y_pred, dim=1).cpu().numpy()
        true = y_true.view(-1).cpu().numpy()
        return {
            "Acc_7": round(accuracy_score(true, pred), 4),
            "F1_macro": round(f1_score(true, pred, average="macro"), 4),
        }

    def do_train(self, model, dataloader, return_epoch_results=False):
        optimizer = optim.Adam(model.parameters(), lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=self.args.patience)

        key_eval = self.args.get("KeyEval", "Acc_7")
        min_or_max = "min" if key_eval == "Loss" else "max"
        best_valid = 1e8 if min_or_max == "min" else -1e8
        best_epoch, epochs = 0, 0

        if return_epoch_results:
            epoch_results = {"train": [], "valid": [], "test": []}

        while True:
            epochs += 1
            model.train()
            y_pred, y_true = [], []
            train_loss = 0.0

            left_epochs = self.args.update_epochs
            with tqdm(dataloader["train"]) as td:
                for batch_data in td:
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1

                    frame = batch_data["frame"].to(self.args.device).float()
                    phys = batch_data["phys"].to(self.args.device).float()
                    fea = batch_data["fea"].to(self.args.device).float()
                    labels = batch_data["label"].to(self.args.device).view(-1).long()

                    output = model(fea, phys, frame)
                    w = output["channel_weight"]

                    y_pred.append(output["logits_c"].detach().cpu())
                    y_true.append(labels.detach().cpu())

                    loss_task_l = self.criterion(output["logits_l"], labels)
                    loss_task_v = self.criterion(output["logits_v"], labels)
                    loss_task_a = self.criterion(output["logits_a"], labels)
                    loss_task_m = self.criterion(output["logits_c"], labels)

                    l_dist = F.cross_entropy(output["logits_l"], labels, reduction="none")
                    v_dist = F.cross_entropy(output["logits_v"], labels, reduction="none")
                    a_dist = F.cross_entropy(output["logits_a"], labels, reduction="none")
                    dist = torch.zeros(labels.shape[0], 3, device=self.args.device)
                    s = 1 / (l_dist + 0.1) + 1 / (v_dist + 0.1) + 1 / (a_dist + 0.1)
                    dist[:, 0] = (1 / (l_dist + 0.1)) / s
                    dist[:, 1] = (1 / (v_dist + 0.1)) / s
                    dist[:, 2] = (1 / (a_dist + 0.1)) / s
                    loss_sim = torch.mean(torch.mean((dist.detach() - w) ** 2, dim=-1))
                    loss_ety = entropy_balance(w)

                    loss_ud = uni_distill(
                        output["c_proj"],
                        (
                            output["l_proj"] * w[:, 0].view(-1, 1)
                            + output["v_proj"] * w[:, 1].view(-1, 1)
                            + output["a_proj"] * w[:, 2].view(-1, 1)
                        ).detach(),
                    )

                    loss = loss_task_m + (loss_task_l + loss_task_v + loss_task_a) / 3 + 0.1 * (
                        loss_ety + 0.1 * loss_sim
                    ) + 0.1 * loss_ud
                    loss.backward()
                    train_loss += loss.item()

                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()

            train_loss = train_loss / max(1, len(dataloader["train"]))
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self._metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} TRAIN-({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} {dict_to_str(train_results)}"
            )

            val_results = self.do_test(model, dataloader["valid"], mode="VAL")
            # test_results = self.do_test(model, dataloader["test"], mode="TEST")
            cur_valid = val_results[key_eval]
            scheduler.step(val_results["Loss"])

            is_better = cur_valid <= (best_valid - 1e-6) if min_or_max == "min" else cur_valid >= (best_valid + 1e-6)
            if is_better:
                best_valid, best_epoch = cur_valid, epochs
                torch.save(model.state_dict(), self.args["model_save_path"])

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results["train"].append(train_results)
                epoch_results["valid"].append(val_results)
                # epoch_results["test"].append(test_results)

            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False, f=0):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    frame = batch_data["frame"].to(self.args.device).float()
                    phys = batch_data["phys"].to(self.args.device).float()
                    fea = batch_data["fea"].to(self.args.device).float()
                    labels = batch_data["label"].to(self.args.device).view(-1).long()
                    output = model(fea, phys, frame)

                    loss = self.criterion(output["logits_c"], labels)
                    eval_loss += loss.item()
                    y_pred.append(output["logits_c"].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / max(1, len(dataloader))
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self._metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")
        return eval_results
