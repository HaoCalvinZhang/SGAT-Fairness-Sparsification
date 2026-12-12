"""Split-local utility and group fairness with fixed one-vs-rest support."""

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F


class SplitMetrics:
    """Build supports once. Unknown groups still contribute to classification CE."""

    def __init__(self, y, group, split, classes, group_ids, min_support=1):
        if min_support < 1:
            raise ValueError("min_support must be positive")
        self.ids = torch.where(split & (y >= 0))[0]
        if not self.ids.numel():
            raise ValueError("requested split has no labeled vertices")
        self.y = y[self.ids]
        if self.y.max().item() >= classes:
            raise ValueError(
                "split contains a class absent from the training vocabulary"
            )
        self.classes = classes
        self.class_count = torch.bincount(self.y, minlength=classes)
        self.represented_classes = int((self.class_count > 0).sum())
        self.chance_balanced_acc = (
            1.0 / self.represented_classes if self.represented_classes >= 2 else None
        )
        self.group_ids = group_ids
        self.class_ids = [1] if classes == 2 else list(range(classes))
        self.group_count = len(group_ids)
        self.observed = group[self.ids] >= 0
        observed_groups = group[self.ids][self.observed]
        self.group_index = torch.searchsorted(group_ids, observed_groups)
        self.count = torch.bincount(self.group_index, minlength=self.group_count)
        self.outcome = F.one_hot(self.y[self.observed], classes).float()
        self.positives = self.by_group(self.outcome)
        self.negatives = self.count[:, None] - self.positives
        self.supported_groups = self.group_count >= 2 and bool(
            (self.count >= min_support).all()
        )
        self.supported_eo = self._eligible(self.positives, min_support)
        self.supported_fpr = self._eligible(self.negatives, min_support)
        self.min_support = min_support

    def by_group(self, values):
        result = values.new_zeros((self.group_count,) + values.shape[1:])
        return result.index_add_(0, self.group_index, values)

    def _eligible(self, counts, minimum):
        if self.group_count < 2:
            return [False] * self.classes
        return (counts >= minimum).all(0).tolist()

    def evaluate(self, logits, *, hard, detailed=False):
        logits = logits[self.ids]
        p = logits.softmax(1)
        # The binary protocol fixes the threshold, including exact ties.
        pred = (p[:, 1] >= 0.5).long() if self.classes == 2 else logits.argmax(1)
        probs = F.one_hot(pred, self.classes).to(p) if hard else p
        loss = F.cross_entropy(logits, self.y, reduction="none")
        correct = (pred == self.y).to(p)
        # Include every labeled vertex, including vertices without a group.
        # Accumulate integer true positives before calculating class recalls.
        balanced_acc = None
        if self.represented_classes >= 2:
            hits = torch.zeros_like(self.class_count).index_add_(
                0, self.y, (pred == self.y).long()
            )
            recalls = hits.double() / self.class_count.clamp_min(1)
            balanced_acc = recalls.sum() / self.represented_classes
        metrics = {
            "ce": loss.mean(),
            "acc": correct.mean(),
            "balanced_acc": balanced_acc,
            "dp": None,
            "eo": None,
            "eod": None,
            "cegap": None,
            "acc_gap": None,
            "worst_acc": None,
        }
        per_class = {
            c: {"dp": None, "eo": None, "fpr_gap": None, "eod": None}
            for c in self.class_ids
        }
        if self.group_count:
            obs_p = probs[self.observed]
            positive = self.by_group(obs_p)
            tp = self.by_group(obs_p * self.outcome)
            fp = positive - tp
            group_acc = self.by_group(correct[self.observed]) / self.count.clamp_min(1)
            if self.supported_groups:
                group_mean_ce = self.by_group(loss[self.observed]) / self.count
                metrics.update(
                    cegap=(group_mean_ce - loss.mean()).abs().mean(),
                    acc_gap=group_acc.max() - group_acc.min(),
                    worst_acc=group_acc.min(),
                )
                dp = positive / self.count[:, None]
                dp = dp.amax(0) - dp.amin(0)
                tpr = tp / self.positives.clamp_min(1)
                tpr = tpr.amax(0) - tpr.amin(0)
                fpr = fp / self.negatives.clamp_min(1)
                fpr = fpr.amax(0) - fpr.amin(0)
                for c, entry in per_class.items():
                    entry["dp"] = dp[c]
                    if self.supported_eo[c]:
                        entry["eo"] = tpr[c]
                    if self.supported_fpr[c]:
                        entry["fpr_gap"] = fpr[c]
                    if self.supported_eo[c] and self.supported_fpr[c]:
                        entry["eod"] = torch.maximum(tpr[c], fpr[c])
                for key in ("dp", "eo", "eod"):
                    valid = [
                        row[key] for row in per_class.values() if row[key] is not None
                    ]
                    metrics[key] = torch.stack(valid).mean() if valid else None
        if not detailed:
            return metrics
        report = {k: float(v) if v is not None else None for k, v in metrics.items()}
        report.update(
            count=len(self.y),
            represented_classes=self.represented_classes,
            chance_balanced_acc=self.chance_balanced_acc,
            min_support=self.min_support,
            excluded_unknown_group=int((~self.observed).sum()),
            group_counts=dict(
                zip(map(str, self.group_ids.tolist()), self.count.tolist())
            ),
            per_class={
                str(c): {k: float(v) if v is not None else None for k, v in row.items()}
                for c, row in per_class.items()
            },
            undefined={
                k: "fewer than two groups, or insufficient support in a required group/outcome"
                for k, v in metrics.items()
                if v is None
            },
        )
        if balanced_acc is None:
            report["undefined"]["balanced_acc"] = "fewer than two represented classes"
        report["supported_classes"] = {
            k: sum(row[k] is not None for row in per_class.values())
            for k in ("dp", "eo", "eod")
        }
        report["aggregation"] = (
            "positive class"
            if self.classes == 2
            else "macro over supported one-vs-rest classes"
        )
        report["group_confusion"] = {}
        if self.group_count:
            for i, g in enumerate(self.group_ids.tolist()):
                report["group_confusion"][str(g)] = {
                    str(c): {
                        "tp": int(tp[i, c]),
                        "fp": int(fp[i, c]),
                        "fn": int(self.positives[i, c] - tp[i, c]),
                        "tn": int(self.negatives[i, c] - fp[i, c]),
                        "positive_rate": float(positive[i, c] / self.count[i])
                        if self.count[i]
                        else None,
                    }
                    for c in self.class_ids
                }
        y, guesses, scores = (
            self.y.cpu().numpy(),
            pred.cpu().numpy(),
            p.detach().cpu().numpy(),
        )
        positives = np.bincount(y, minlength=self.classes)
        predicted = np.bincount(guesses, minlength=self.classes)
        true_pos = np.bincount(y[y == guesses], minlength=self.classes)
        denominator = positives + predicted
        f1 = np.divide(
            2 * true_pos, denominator, out=np.zeros(self.classes), where=denominator > 0
        )
        report["macro_f1"] = float(f1.mean())
        aucs = []
        for c in self.class_ids:
            pos = y == c
            n1 = int(pos.sum())
            n0 = len(y) - n1
            if n1 and n0:
                ranks = rankdata(scores[:, c], method="average")
                aucs.append((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        report["roc_auc"] = float(np.mean(aucs)) if aucs else None
        if not aucs:
            report["undefined"]["roc_auc"] = (
                "no class with both positive and negative examples"
            )
        return report
