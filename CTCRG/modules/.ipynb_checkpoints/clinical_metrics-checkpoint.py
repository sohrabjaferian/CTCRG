import torch
from collections import defaultdict

class ClinicalEvaluator:
    def __init__(self, chexbert_model, tokenizer, device):
        self.model = chexbert_model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def encode(self, reports):
        tokens = self.tokenizer(
            reports,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        logits = self.model(**tokens).logits
        return (logits > 0).int()

    def evaluate(self, gt_reports, gen_reports):
        gt_labels = self.encode(gt_reports)
        gen_labels = self.encode(gen_reports)

        tp = (gt_labels & gen_labels).sum().item()
        fp = ((1 - gt_labels) & gen_labels).sum().item()
        fn = (gt_labels & (1 - gen_labels)).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        return {
            "CE_Precision": precision,
            "CE_Recall": recall,
            "CE_F1": f1
        }
