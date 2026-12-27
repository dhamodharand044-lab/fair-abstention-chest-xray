"""Which arithmetic is exact enough for a language model? No labels, sex or age are read.

    python diagnose_fast.py --model medgemma

The same 40 X-rays are scored four times with the same 4-bit weights, with more and more of the
calculation done in 32-bit (see infer.ARITHMETICS). The last one is the reference. The model uses
the first arithmetic that passes all three limits below, which were fixed before MedGemma and
Qwen3-VL were measured. Only summary numbers are printed and saved.
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import spearmanr

import infer
import settings as S
from data import SOURCES, read_images
from phase2_pilot import pilot_sample

N = len(infer.SCORE_COLS)
RANK, ERROR, ERROR_ONE = 0.99, 0.10, 0.20       # the last is for each finding by itself


def compare(a, ref):
    """a, ref: X-rays x single-wording scores."""
    ma, mr = (x.reshape(len(x), -1, len(S.PROMPTS)).mean(axis=2) for x in (a, ref))
    spread = mr.std(axis=0, ddof=1)
    error = np.sqrt(((ma - mr) ** 2).mean(axis=0))
    out = {"rank_agreement": float(spearmanr(a.ravel(), ref.ravel())[0]),
           "error_share": float(np.sqrt(((ma - mr) ** 2).mean()) / spread.mean()),
           "error_share_by_finding": dict(zip(S.QUESTIONS, (error / spread).round(4).tolist())),
           "average_shift_by_finding": dict(zip(S.QUESTIONS,
                                                (ma - mr).mean(axis=0).round(3).tolist())),
           "rank_by_finding": {f: round(float(spearmanr(ma[:, j], mr[:, j])[0]), 4)
                               for j, f in enumerate(S.QUESTIONS)},
           "largest_difference_one_wording": round(float(np.abs(a - ref).max()), 3)}
    out["passes"] = bool(out["rank_agreement"] >= RANK and out["error_share"] <= ERROR
                         and (error / spread).max() <= ERROR_ONE)
    out["rank_agreement"], out["error_share"] = (round(out[k], 4) for k in
                                                 ("rank_agreement", "error_share"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["medgemma", "gemma", "qwen"])
    p.add_argument("--n", type=int, default=40)
    a = p.parse_args()
    scorer = infer.load(a.model, arithmetic="16bit")
    pictures = [im for _, im in read_images(pilot_sample(a.n), *SOURCES["nih"])]
    runs, seconds = {}, {}
    for how in infer.ARITHMETICS:
        scorer.widen(how)
        scorer.score(pictures[0])                       # warm-up, not timed
        start = time.time()
        runs[how] = np.array([scorer.score(im)[:N] for im in pictures])
        seconds[how] = round((time.time() - start) / len(pictures), 2)
        print(f"{how}: {seconds[how]} s per X-ray", flush=True)
    ref = runs["full32"]
    out = {"model": a.model, "xrays": len(pictures), "seconds_per_xray": seconds,
           "spread_by_finding": dict(zip(S.QUESTIONS, ref.reshape(
               len(ref), -1, len(S.PROMPTS)).mean(axis=2).std(axis=0, ddof=1).round(3).tolist())),
           **{f"{how} against full32": compare(runs[how], ref) for how in infer.ARITHMETICS[:3]}}
    out["use"] = next((how for how in infer.ARITHMETICS[:3]
                       if out[f"{how} against full32"]["passes"]), "full32")
    try:
        import torch
        if torch.cuda.is_available():
            out["peak_video_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except ImportError:
        pass
    (S.WORK / f"phase2_arithmetic_{a.model}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("RESULT: use", out["use"])


if __name__ == "__main__":
    main()
