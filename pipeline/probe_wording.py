"""Does the model answer each question directly? Looks only at the first answer word, on 10
X-rays, and never at accuracy or labels.

    python probe_wording.py --model medgemma
"""
import argparse

import numpy as np

import infer
import settings as S
from data import SOURCES, read_images
from phase2_pilot import pilot_sample

SPARE_RATINGS = [       # only looked at if the one in settings.py is not answered with a digit
    "How likely is it that this chest X-ray shows {f}? Reply with one digit from 1 (very "
    "unlikely) to 5 (very likely).",
    "Rate from 1 to 5 how sure you are that this chest X-ray shows {f}. Reply with only the "
    "number."]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["medgemma", "gemma", "qwen"])
    a = p.parse_args()
    scorer = infer.load(a.model)
    pictures = [im for _, im in read_images(pilot_sample().head(10), *SOURCES["nih"])]
    k, n = len(infer.MASS_COLS), len(infer.RATES)
    mass = np.array([scorer.score(im)[-k:] for im in pictures])
    for name, col in zip([*S.PROMPTS, S.RATING], mass.T):
        print(f"median {np.median(col):.3f}  lowest {col.min():.3f}  {name}")
    for text in SPARE_RATINGS:
        scorer.texts[-n:] = [text.format(f=q) for q in S.QUESTIONS.values()]
        col = np.array([scorer.score(im)[-1] for im in pictures])
        print(f"spare rating: median {np.median(col):.3f}  lowest {col.min():.3f}  {text}")
    print("RESULT:", "ready" if np.median(mass, axis=0).min() >= 0.80 else "not ready")


if __name__ == "__main__":
    main()
