# modules/metrics.py

from pycocoevalcap.bleu.bleu import Bleu
# from pycocoevalcap.rouge import Rouge
from pycocoevalcap.rouge.rouge import Rouge


def compute_scores(gts, res):
    scorers = [
        (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
        (Rouge(), "ROUGE_L"),
    ]

    eval_res = {}
    for scorer, method in scorers:
        score, _ = scorer.compute_score(gts, res)
        if isinstance(method, list):
            for sc, m in zip(score, method):
                eval_res[m] = sc
        else:
            eval_res[method] = score


    return eval_res
