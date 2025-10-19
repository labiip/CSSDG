import torch
from torch import Tensor
from typing import Tuple
from sklearn.metrics import roc_auc_score
import numpy as np


class Metrics:

    def __init__(self, num_classes: int, ignore_label: int, device) -> None:
        self.ignore_label = ignore_label
        self.num_classes = num_classes
        self.hist = torch.zeros(num_classes, num_classes).cuda()
        self.pred_probs_list = []  # List to store prediction probabilities
        self.target_list = []  # List to store target labels

    def update(self, pred: Tensor, target: Tensor) -> None:
        # Store prediction probabilities and target labels
        self.pred_probs_list.append(pred.cpu().numpy())
        self.target_list.append(target.cpu().numpy())

        pred = pred.argmax(dim=1)
        keep = target != self.ignore_label
        self.hist += torch.bincount(target[keep] * self.num_classes + pred[keep],
                                    minlength=self.num_classes ** 2).view(self.num_classes, self.num_classes)

    def compute_iou(self) -> Tuple[Tensor, Tensor]:
        ious = self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1) - self.hist.diag())
        if self.ignore_label < self.num_classes:
            ious[self.ignore_label] = torch.tensor(float('nan'))
        miou = ious[~ious.isnan()].mean().item()
        ious *= 100
        miou *= 100
        return ious.cpu().numpy().round(2).tolist(), round(miou, 2)

    def compute_f1(self) -> Tuple[Tensor, Tensor]:
        f1 = 2 * self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1))
        if self.ignore_label < self.num_classes:
            f1[self.ignore_label] = torch.tensor(float('nan'))
        mf1 = f1[~f1.isnan()].mean().item()
        f1 *= 100
        mf1 *= 100
        return f1.cpu().numpy().round(2).tolist(), round(mf1, 2)

    def compute_pixel_acc(self) -> Tuple[Tensor, Tensor]:
        acc = self.hist.diag() / self.hist.sum(1)
        if self.ignore_label < self.num_classes:
            acc[self.ignore_label] = torch.tensor(float('nan'))
        macc = acc[~acc.isnan()].mean().item()
        acc *= 100
        macc *= 100
        return acc.cpu().numpy().round(2).tolist(), round(macc, 2)

    def compute_oa(self):
        oa = self.hist.diag().sum() / self.hist.sum()
        return oa.item()

    def compute_auc(self) -> Tuple[Tensor, Tensor]:
        """
        Compute AUC for each class using One-vs-Rest approach.
        """
        pred_probs = np.concatenate(self.pred_probs_list, axis=0)
        targets = np.concatenate(self.target_list, axis=0)
        auc_scores = []

        for i in range(self.num_classes):
            if i == self.ignore_label:
                continue
            binary_target = (targets == i).astype(int)
            class_probs = pred_probs[:, i]
            try:
                auc = roc_auc_score(binary_target, class_probs)
            except ValueError as e:
                print(f"Error computing AUC for class {i}: {e}")
                auc = np.nan
            auc_scores.append(auc)

        auc_scores = np.array(auc_scores)
        mauc = np.nanmean(auc_scores)  # Ignore NaN values when computing mean
        return auc_scores.round(2).tolist(), round(mauc, 2)




