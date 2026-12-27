"""Every choice that affects a result lives here. Freeze this file at the end of phase 2."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the "Frontier paper 2" folder
DATA = ROOT / "datasets"
WORK = ROOT / "work"                                # everything the pipeline writes

SEED = 20261225
MIN_AGE = 18                                        # adults only
AGE_BINS = [18, 40, 65, 200]                        # lower edges, in years
AGE_NAMES = ["18-39", "40-64", "65+"]               # NIH has only 313 study patients over 80

# finding -> how each dataset names it
NIH_FINDINGS = {"Cardiomegaly": "Cardiomegaly", "Pleural effusion": "Effusion",
                "Atelectasis": "Atelectasis", "Pneumothorax": "Pneumothorax"}
TAIX_FINDINGS = {"Cardiomegaly": ["HeartSize"],
                 "Pleural effusion": ["PleuralEffusion_Right", "PleuralEffusion_Left"],
                 "Atelectasis": ["Atelectasis_Right", "Atelectasis_Left"],
                 "Lung opacity": ["PulmonaryOpacities_Right", "PulmonaryOpacities_Left"]}
# TAIX grades: 0 none, 1 questionable, 2 mild, 3 moderate, 4 severe.
# Heart size: 0 normal, 1 borderline, 2 enlarged, 3 massively enlarged.
TAIX_PRESENT = 2                                    # grade >= 2 counts as present
TAIX_UNSURE = 1                                     # grade 1 is left out
                                                    # phase 7 repeats this with grade >= 3

N_FOLDS = 5          # cut-offs and bands are set on 4 folds and judged on the fifth, in turn,
                     # so every sick patient counts once in the results

# ---------- models ----------
MODELS = {"medgemma": "google/medgemma-1.5-4b-it",      # main; accept its terms on Hugging Face
          "gemma": "google/gemma-3-4b-it",              # same family without medical training
          "qwen": "Qwen/Qwen3-VL-4B-Instruct",          # different family, open licence
          "densenet": "densenet121-res224-mimic_ch"}    # ordinary X-ray classifier, for contrast
MAIN_MODEL = "medgemma"                                 # scores every study X-ray
COMPARE_MODELS = ["gemma", "qwen"]                      # score a reduced NIH sample:
COMPARE_HEALTHY = 4000                                  # all sick patients + this many others
# arithmetic per language model: the first in infer.ARITHMETICS that passes diagnose_fast.py
ARITHMETIC = {"medgemma": "16bit", "gemma": "full32", "qwen": "16bit"}
# Gemma 3 and DenseNet failed the accuracy rule of phase 2, so the main run leaves them out
MAIN_RUN_MODELS = ["medgemma", "qwen"]
QUESTION_GROUP = 4                                      # questions at once; fits 6 GB

# every X-ray gets every question; each finding is only analysed where a label exists
QUESTIONS = {"Cardiomegaly": "cardiomegaly", "Pleural effusion": "pleural effusion",
             "Atelectasis": "atelectasis", "Pneumothorax": "pneumothorax",
             "Lung opacity": "lung opacity"}
# Every wording ends the same way. Without it MedGemma often starts a sentence instead of
# answering, and its yes/no score would come from a small part of its probability.
END = " Reply with one word, yes or no."
PROMPTS = ["Does this chest X-ray show {f}?" + END,
           "Is {f} present in this chest radiograph?" + END,
           "Look at the image. Is there evidence of {f}?" + END,
           "You are reading a chest X-ray. Would you report {f}?" + END,
           "Chest radiograph. {f}: yes or no?" + END]
RATING = ("On a scale of 1 to 5, how likely is {f} on this chest X-ray? 1 means very unlikely "
          "and 5 means very likely. Reply with one digit, 1, 2, 3, 4 or 5, and nothing else.")
