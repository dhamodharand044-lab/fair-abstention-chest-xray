# Missed disease by sex and age when a medical vision-language model abstains on chest X-rays

Analysis code, summary tables and the analysis plan of the study. The paper is not published yet. The reference will be added here.

**No X-rays and no patient-level tables are in this repository.** The three datasets are public and must be downloaded from their owners.

## What is here

| Folder | Content |
|---|---|
| `pipeline/` | The code, exactly as it was run |
| `plan/analysis-plan.md` | The analysis plan, version 1.18, with the changes made during the study |
| `results/Supplementary_Tables.xlsx` | The workbook of the paper |
| `results/work/` | Summary tables written by the main analysis (phases 1 to 7) |
| `results/revision_checks/` | Summary tables written by the added checks (`p1_audit.py`) |

`results/revision_checks/inputs_sha256.json` lists the checksums of the patient-level files that the results were made from. Those files stay with the author.

## Data

Put the downloads next to `pipeline/`:

```
datasets/nih/data/*.parquet         NIH ChestX-ray14: https://huggingface.co/datasets/timm/nih-chest-xray-14
datasets/taix/data/test-*.parquet   TAIX-Ray, test part: https://huggingface.co/datasets/TLAIM/TAIX-Ray (CC BY 4.0)
datasets/rsna/*.json                RSNA readings: one file with "annotations" and one with "mappings" in its name
```

The NIH Clinical Center provides ChestX-ray14 at https://nihcc.app.box.com/v/ChestXray-NIHCC. The RSNA readings are described at https://doi.org/10.1148/ryai.2019180041. `slake_match.py` downloads the SLAKE pictures itself.

MedGemma and Gemma need a Hugging Face account that has accepted their terms.

## Environment

The study ran on one Windows laptop with a 6 GB graphics card (RTX 4050) and Python 3.11.6.

| Package | Version |
|---|---|
| torch | 2.11.0+cu128 |
| transformers | 5.27.1 |
| bitsandbytes | 0.51.0 |
| accelerate | 1.16.0 |
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| scipy | 1.17.1 |
| pillow | 13.0.0 |
| pyarrow | 23.0.1 |

| Model | Revision |
|---|---|
| google/medgemma-1.5-4b-it (main) | 91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b |
| Qwen/Qwen3-VL-4B-Instruct | ebb281ec70b05090aa6165b016eac8ec08e71b17 |
| google/gemma-3-4b-it (quick test only) | 093f9f388b31de276ce2de164bdc2081324b9767 |

On Windows, install torch and torchvision from `https://download.pytorch.org/whl/cu128`, then `pip install -r pipeline/requirements.txt`.

## Order of the runs

Run everything inside `pipeline/`. Results go to a new folder `work/`.

```
python phase1_prepare.py                       patient tables
python phase2_pilot.py --model medgemma        quick test (also qwen, gemma, densenet)
python phase3_run.py --model medgemma          scores of all study X-rays, about 21 hours (also qwen)
python phase3_run.py --check
python slake_match.py
python slake_confirm.py
python phase4_audit.py                         the four main tests
python phase5_explain.py                       exploratory
python phase6_correct.py                       the worst-group band
python stage2_verify.py                        second calculation
python phase7_freeze.py                        freezes the rule before the second hospital
python phase7_transfer.py                      TAIX-Ray
python phase7_labels.py                        RSNA and label errors
python phase7_precision.py                     pneumothorax with 16-bit weights, exploratory
python phase7_posthoc.py                       pooled band, added after the results were seen
python stage3_verify.py                        second calculation
python p1_audit.py                             added checks, exploratory
```

Every choice that affects a result is in `settings.py` and `rules.py`. `frozen_nih_rule.json` is the rule that was used unchanged in the second hospital.

## Tests

```
cd pipeline
python -m pytest -q test_rules.py test_stage2.py test_stage3.py test_pipeline.py
```

They use made-up patients and need no download.

## Use of AI

An AI assistant (Claude Opus 5.6, Anthropic) wrote this code, including the second calculations (`stage2_verify.py`, `stage3_verify.py`), and ran it under the author's direction. Agreement between the two calculations is therefore not a check by a person.

## Not for clinical use

This is research code. Referral to a doctor was simulated. It must not be used to diagnose or to decide about care.

## Licence

MIT, see `LICENSE`. The datasets and the models keep the terms of their owners.
