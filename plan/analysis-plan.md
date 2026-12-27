> Public copy of the analysis plan, version 1.18 (27 December 2026). The only change from the working file is that the author's initials are replaced by "the author". Changes made while the study ran are described in the text with their dates. The plan was not registered publicly.

# Fair abstention across patient groups: implementation pipeline

**Data:** NIH ChestX-ray14 (main), RSNA Pneumonia (label check), TAIX-Ray (second hospital)
**Groups compared:** sex and age. Race is dropped, because none of these three datasets records it.
**Who runs it:** Claude, on the author's laptop. The author reviews the results and approves each stage.
**Version:** 1.18, 27 December 2026. Version 1.18 records the outside review of phases 7 and 8: the paper and report were corrected (label-error simulation, wording on reference definitions, second-hospital numbers, methods), and no result was recalculated. Main message on labels, wording of the review: "Estimated gaps varied with the reference definition and recalibration." Version 1.17: Adds the phase 7 results, one comparison made after they were seen, and the state of the paper draft. The phase 7 plan itself was fixed in version 1.16, before any cut-off, referral or group result was calculated on TAIX-Ray or RSNA, and has not been changed.
**Rule from the author:** everything runs on the author's laptop through Claude. No Kaggle, Colab or other outside computing service is used. X-rays never leave the laptop. The model files still have to be downloaded once; after that, the runs need no internet.

## 1. The project on one page

A vision-language model (VLM) looks at a chest X-ray and answers "is this finding present?". When it is unsure it can **abstain**, which means the case goes to a doctor. Abstaining makes the model safer on average. This project asks whether it makes it safer **for everyone**.

Two numbers carry the paper:

- **Silent miss rate:** of all sick patients in a group, the share the model calls healthy without sending them to a doctor. Lower is better.
- **Rescue rate:** of the sick patients the model would have missed, the share that abstention sends to a doctor. Higher is better.

| Question | What we expect (hypothesis) | Answered in |
|---|---|---|
| RQ1. Is rescue equal across groups? | H1: with one shared rule, rescue and silent miss rates differ by sex and by age | Phase 4 |
| RQ2. Why do gaps appear? | H2: mostly because groups get systematically higher or lower scores, so one shared cut-off fits them unequally | Phase 5 |
| RQ3. Does the kind of confidence score matter? | H3: the size of the gap changes with the score used | Phase 5 |
| RQ4. Can a rule fix it without knowing the patient's group? | H4: the worst-group band is shown, with about 95% confidence for all groups together, to keep silent misses at 10% or less in every group, with at most 10 points more referrals | Phase 6 |
| RQ5. Does the fix survive in another hospital? | H5: it needs a small local re-tuning set | Phase 7 |

## 2. Three stages, two gates

| Stage | Phases | Ends with |
|---|---|---|
| **Stage 1: Build the evidence** | 1 Prepare data, 2 Quick test, 3 Main run | **Gate A:** checks pass **and** the author approves |
| **Stage 2: Main science** | 4 Fairness audit, 5 Explain, 6 Correct | **Gate B:** checks pass **and** the author approves |
| **Stage 3: Prove and publish** | 7 Second hospital and label check, 8 Write paper | The author approves the draft |

A stage does not start until the gate before it is passed and approved. Inside a stage, the phases run in order and the author gets the results after each one.

### Where everything lives on the laptop

```
Frontier paper 2/
  datasets/    the three downloads (never changed)
  pipeline/    the code
  work/        tables, scores, results and figures made by the code
  env/         the Python environment for the models (made in phase 2)
```

### Laptop limits and what they mean

| Item | Laptop | Consequence |
|---|---|---|
| Graphics card | RTX 4050, 6 GB | A 4-billion-parameter model must be loaded in 4-bit form. Phase 2 tests whether that changes the answers |
| Memory | 15.7 GB, about 5 GB free when checked | X-rays are streamed in small groups. Close other programs during runs |
| Disk | about 120 GB free | Models and environment should need roughly 35 to 45 GB (estimate) |
| Security | Windows Application Control blocked one library earlier | Tested in phase 2: PyTorch and the other tools run |

### Rules that protect the study

1. One X-ray per patient, so patients count equally and the statistics are valid.
2. Every setting is in `settings.py`. It is frozen and dated at Gate A, **before** anyone sees a result by sex or age.
3. X-rays and patient-level tables stay on the laptop. Only summary tables leave it.
4. A negative result is still reported.
5. No outside computing service. If something does not fit on the laptop, the study is made smaller rather than moved elsewhere.

---

# Stage 1: Build the evidence

## Phase 1. Prepare data

**Status: done on the real data, including the re-run with the final age groups.**

**Goal:** one clean table per dataset, one X-ray per adult patient, with sex, age group and findings.

**Steps**
1. Read only the small columns of each file (not the pictures) and remember where each X-ray is stored.
2. Keep patients aged 18 or over with a recorded sex. TAIX-Ray stores age in days, so divide by 365.25.
3. Match the findings:

| Finding | NIH label | TAIX-Ray column | RSNA |
|---|---|---|---|
| Enlarged heart | Cardiomegaly | HeartSize, grade 2 or 3 | none |
| Pleural effusion | Effusion | worse of right and left, grade 2 to 4 | none |
| Atelectasis | Atelectasis | worse of right and left, grade 2 to 4 | none |
| Pneumothorax | Pneumothorax | not recorded | none |
| Lung opacity | not used (no equivalent label) | worse of right and left, grade 2 to 4 | final radiologist reading |

   In TAIX-Ray, grade 0 is none, 1 questionable, 2 mild, 3 moderate and 4 severe. For heart size, 1 is borderline, 2 enlarged and 3 massively enlarged ([TAIX-Ray paper, Table 1](https://doi.org/10.1038/s41597-026-07271-7), found through PubMed). Grade 1 is left out of the main analysis.
4. Link RSNA to NIH by image name. The RSNA X-rays are NIH X-rays, so the 4 GB RSNA zip never has to be opened.
5. Pick one X-ray per patient at random with a fixed seed.
6. Give each patient a fold number from 0 to 4, balanced by sex and age.
7. Count sick patients in each group and save 12 sample pictures per dataset for a visual check.

**Run:** `python phase1_prepare.py` (about 15 seconds)

**What you get:** `nih_study.csv`, `rsna_study.csv`, `taix_study.csv`, `phase1_counts.csv`, `phase1_flow.csv`, `phase1_summary.csv`, three sample pictures.

### Phase 1 results on your data

| Dataset | X-rays | Adult X-rays | Study patients | Median age | Female |
|---|---|---|---|---|---|
| NIH | 112,120 | 106,718 | **29,324** | 49 | 46% |
| RSNA (within NIH) | 29,684 with a final reading, all matched | 28,198 | **11,661** | 50 | 45% |
| TAIX-Ray (test part) | 42,928 | 42,666 | **9,438** | 69 | 36% |

Sick patients per group:

| Dataset and finding | Female | Male | 18-39 | 40-64 | 65+ |
|---|---|---|---|---|---|
| NIH enlarged heart | 412 | 298 | 173 | 381 | 156 |
| NIH pleural effusion | 850 | 855 | 351 | 1,020 | 334 |
| NIH atelectasis | 770 | 1,151 | 325 | 1,179 | 417 |
| NIH pneumothorax | 251 | 182 | 116 | 247 | **70** |
| RSNA lung opacity | 591 | 829 | 390 | 777 | 253 |
| TAIX enlarged heart | 1,411 | 2,764 | 119 | 1,286 | 2,770 |
| TAIX pleural effusion | 1,756 | 2,846 | 191 | 1,463 | 2,948 |
| TAIX atelectasis | 2,496 | 4,409 | 319 | 2,358 | 4,228 |
| TAIX lung opacity | 1,116 | 2,210 | 204 | 1,087 | 2,035 |

As a guide, 197 sick patients per group are needed to tell a 10% miss rate from a 20% one (80% power, 5% significance).

### What the counts changed

1. **Ages 65-79 and 80+ are merged into 65+.** NIH has only 313 study patients over 80, with 9 to 27 sick per finding. That is too few to say anything. TAIX-Ray can still show 80+ separately, as an extra.
2. **Rotation instead of a half-and-half split.** Splitting patients in half would leave only 161 men with an enlarged heart in the test half. With five folds, cut-offs are set on four folds and judged on the fifth, in turn. Every patient is judged once, by a rule that never saw them, and no sick patients are wasted.
3. **Pneumothorax is left out of the age comparison** (only 70 sick patients aged 65+), but kept for sex.
4. **Atelectasis is a secondary finding in the second hospital.** At grade 2 or above, 79% of TAIX-Ray patients have it, against 7% in NIH, so the two labels probably do not mean the same thing. Phase 7 repeats the analysis with grade 3 or above.

**Checks:** no patient appears twice; ages 18 to 110; every RSNA reading linked; sample pictures look like chest X-rays (seen for all 36). **Passed.** The re-run gave the same patients and the merged 65+ counts above.

## Phase 2. Quick test

**Status: all runs finished. MedGemma and Qwen3-VL go on. Gemma 3 and DenseNet failed the accuracy rule. Waiting for the author to accept MedGemma's one missed check (pneumothorax, 4-bit) and to approve phase 3.**

**Goal:** find out, on 2,000 X-rays, whether the model is usable on this laptop before spending days on it.

**Step 1. Set up.** Create `env/`, install PyTorch with GPU support, transformers, accelerate, bitsandbytes and torchxrayvision, then run `python check_gpu.py`. It must end with `RESULT: ready`.

**Result:** `ready`.

**Step 2. Get the models**

| Name | Model | Why it is included | Access |
|---|---|---|---|
| `medgemma` | [MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it) | Main model, trained for medicine | The author must accept the terms with a free Hugging Face account |
| `gemma` | [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) | Same family without medical training | The author must accept the terms |
| `qwen` | [Qwen3-VL 4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | A different family | Open (Apache 2.0) |
| `densenet` | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) DenseNet, trained on MIMIC-CXR | Ordinary classifier, to show what is special about VLMs | Open |

Was the test data already used to train them? For MedGemma 1.5, no source says it was trained on NIH ChestX-ray14 as a whole, but a few NIH X-rays almost certainly reached it, and more cannot be ruled out:

- **What the makers say.** The [version 1.5 report](https://arxiv.org/abs/2604.05081) uses ChestX-ray14 only as a test set. It says its tests used sources "or splits" of sources held out from training, which does not promise that every image was unseen. The [version 1.5 model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5) names many training sets without ChestX-ray14, but its list says "including". The [first report](https://arxiv.org/abs/2507.05201) marked ChestX-ray14 as unseen.
- **Chest X-rays it was trained on.** MIMIC-CXR, Chest ImaGenome (made from MIMIC-CXR) and, new in 1.5, 605,732 examples from a private hospital system in India.
- **The known overlap.** Its training data include SLAKE, a set of medical questions about pictures: 450 pictures, also used for the part that reads images. [SLAKE](https://arxiv.org/abs/2102.09542) has 642 pictures, and 179 of them are X-rays taken from the NIH collection. So through SLAKE, MedGemma saw at most 179 of the 112,120 NIH X-rays, which is at most 179 of our 29,324 NIH patients (0.6%).
- **Second hospital.** None of these sources mentions TAIX-Ray, so phase 7 is the cleaner test.
- **For the paper:** "ChestX-ray14 is reported only as an evaluation set for MedGemma 1.5. A small overlap through SLAKE is known, and further overlap cannot be ruled out."
- **179 is an upper limit.** It counts all 642 SLAKE pictures, while MedGemma reports training on 450.
- **Planned check, fixed before the main run:** find those X-rays by matching the pictures, then repeat the four main tests without those patients. The method, fixed on 27 December 2026 (`slake_match.py`):
  1. Download SLAKE's pictures once (212 MB, CC BY 4.0). Take every chest X-ray in it, from all its parts.
  2. Compare each with all 112,120 NIH X-rays, as 48 x 48 grey pictures, by correlation.
  3. Set the mark from the data: 1,000 NIH X-rays are compared with those of all other patients, and 99% of these wrong matches must fall below the mark.
  4. Test the method: 1,000 altered NIH copies (smaller, 2% cropped, JPEG) must find their original above the mark in at least 99% of cases. Otherwise the method is not used, and we say so.
  5. Leave out every patient whose X-ray is the best match of a SLAKE picture above the mark, also if the match is doubtful. One patient too many does no harm.
  6. **What happened (27 December 2026): the method missed its own test in step 4.** Only 48.8% of the altered copies were found above the mark (0.965), where 99% was needed. So this method may not be used alone. But all 179 chest X-rays in SLAKE had a match of 0.9999996 or more, which suggests unaltered copies, for which step 4 does not matter.
  7. **Added after seeing this, before any full-size comparison and before any result by sex or age** (`slake_confirm.py`): each of the 179 is compared with its match pixel by pixel at full size. Every right pair must reach a correlation of 0.99. Every wrong pair (the most similar X-ray of another patient) must stay below 0.99. If one fails, the repeat without SLAKE patients is not run.
  8. **Result: passed.** All 179 pairs are identical in every pixel, and the best wrong pair reached 0.961. 177 patients are in SLAKE, and 170 of them are in our study.
  9. Report how many were found, how many are in SLAKE's training part, and compare with the 179 expected. The matched list stays on the laptop.

For Gemma 3 and Qwen3-VL the makers do not publish a full list, so this stays a stated limitation.

**Decision (the author, 25 December 2026):** the one-time MedGemma download is allowed, so MedGemma stays the main model. The author accepts the terms and signs in once. The sign-in is only for downloading. No X-ray is uploaded, and the model then runs offline.

Other small medical models were considered. [MedMO](https://arxiv.org/abs/2602.06965) and [Lingshu](https://arxiv.org/abs/2506.07044) both list NIH chest X-rays among their training data, so testing them on NIH would not be fair.

**Step 3. How a score is made**

For each X-ray and finding, five differently worded questions are asked, such as "Does this chest X-ray show pleural effusion? Reply with one word, yes or no."

```
score for one wording = log P(yes) - log P(no)       at the first answer word
score for the finding = average over the five wordings
```

A sixth question asks for a likelihood from 1 to 5. It gives the "stated confidence" used in phase 5. No text is generated, so answers are repeatable. The X-ray is read once and reused for all 30 questions (5 findings, 6 questions each), asked four at a time so that everything fits in 6 GB. On this laptop that took about 2 seconds instead of 35.

TAIX-Ray pictures are 16-bit, and a plain conversion would turn them white. Each one is first stretched between its own 0.5% and 99.5% brightness levels.

**Step 4. Test sample:** 1,000 NIH patients with at least one of the four findings and 1,000 with none. The script does **not** look at sex or age, so the main result stays unseen.

**Run:** `python phase2_pilot.py --model medgemma`, then the same for `qwen`, `gemma` and `densenet`.

**What you get:** `phase2_auroc_<model>.csv`, `phase2_report_<model>.json`, and one message with a go or no-go.

**Pass rules (each model).** Exception: the 4-bit check was run for MedGemma only. See "Written exception" below.

| Check | Pass |
|---|---|
| Tells sick from healthy | AUROC 0.70 or more for at least 3 of the 4 findings, for the average score over the five wordings, judged on the real patient mix (see the note below) |
| Really answers yes or no | yes and no together hold at least 80% of the probability, for each of the five wordings |
| Really rates from 1 to 5 | the five digits hold at least 80% of the probability. If not, only the rating is dropped for that model |
| Fast method is faithful | on 10 X-rays, ranks answers like the ordinary method (agreement 0.99 or more), and its typical error in the averaged score is at most 10% of the spread between X-rays |
| Arithmetic is exact enough | on 40 X-rays, close to the same model calculated in 32-bit (added 25 December 2026, see the note on arithmetic below) |
| Repeatable | same X-ray twice differs by 0.05 or less |
| 4-bit loading is faithful | on 100 X-rays, rank agreement with the 16-bit model is 0.95 or more for each finding (see the note on this check below). The 16-bit model does not fit the graphics card, so it is split between the graphics card and normal memory, which is slow but possible for 100 X-rays with other programs closed |

**Note on the accuracy rule (changed 25 December 2026, 08:45 UTC, approved by the author).** The first version of the rule did not say which patient mix it applied to. The test sample is half sick on purpose, while about 14% of the study patients have a finding. In the test sample, patients without one finding often have another, which makes the task harder than the real study. The 0.70 mark is unchanged, but it is now judged after weighting patients back to the real mix.

The exact calculation, fixed before MedGemma is scored:

- **Weights:** the 1,000 test patients with at least one of the four findings each count as (all study patients with a finding) / 1,000, which is 4,030 / 1,000 = 4.03. The 1,000 without any count as 25,294 / 1,000 = 25.294.
- **Weighted AUROC:** the weighted share of sick and not-sick pairs in which the sick patient has the higher averaged score. Ties count half.
- **95% range:** 500 resamples, drawn separately within the two halves, using the 2.5th and 97.5th percentiles.
- **Pass:** the weighted AUROC itself, not its range, is 0.70 or more for at least 3 of the 4 findings.

This was decided after seeing Qwen3-VL and DenseNet, and before MedGemma and Gemma 3 were scored. No result by sex or age had been looked at. The paper reports both versions and says this openly.

**Note on the question wording (changed 25 December 2026, about 09:10 UTC).** On 40 X-rays, MedGemma put only 41% of its probability on yes or no, because it often starts a sentence instead ("Based on the image..."). On the 1-to-5 question it put only 0.2% on the digits.

- All five wordings now end with "Reply with one word, yes or no." In a check on 10 X-rays this raised MedGemma's share to between 98% and 100% for each wording, and Qwen3-VL's to 100%. The rating question was reworded too.
- Only the first answer word was looked at when choosing the new wording, never accuracy, sex or age.
- Every vision-language model uses the same new wording. Qwen3-VL had already been scored on 2,000 X-rays with the old one, so it is repeated. Its old scores are kept and reported.
- The checks are now stricter: each wording must pass by itself. The code also refuses to mix scores made with different wordings.

**Results with the final questions: AUROC of the five-wording average on the real patient mix, which decides the pass (test mix in brackets).** Saved values have four decimals, and a last 5 is rounded up. MedGemma's effusion value is saved as 0.9045.

| Model | Effusion | Enlarged heart | Pneumothorax | Atelectasis | Real mix | Test mix |
|---|---|---|---|---|---|---|
| MedGemma | 0.905 (0.875) | 0.935 (0.921) | 0.811 (0.804) | 0.821 (0.736) | **Pass, 4 of 4** | Pass, 4 of 4 |
| Qwen3-VL | 0.866 (0.828) | 0.833 (0.771) | 0.756 (0.681) | 0.746 (0.661) | **Pass, 4 of 4** | Fail, 2 of 4 |
| Gemma 3 | 0.601 (0.586) | 0.499 (0.506) | 0.549 (0.525) | 0.548 (0.532) | **Fail, 0 of 4** | Fail, 0 of 4 |
| DenseNet | 0.831 (0.795) | 0.697 (0.632) | 0.659 (0.595) | 0.720 (0.642) | **Fail, 2 of 4** | Fail, 1 of 4 |

**Gemma 3 is dropped under the preset rule** (decided 25 December 2026, before any result by sex or age). It passed every technical check, but its answers are close to guessing. Miss and rescue gaps of a model that cannot tell sick from healthy would say little about abstention.

- **What is lost:** the paper cannot say whether medical training changes the gaps between groups. Qwen3-VL differs from MedGemma in too many ways to answer that.
- **What is still reported:** Gemma 3's full pilot result, next to MedGemma's. Two cautions go with it: Gemma 3 was calculated in 32-bit and MedGemma in 16-bit (each passed the arithmetic check that way), and Gemma 3's 4-bit version was not compared with its full version. It shows how these two loaded models did on this task, not what medical training does.
- **What it saves:** about 8.6 hours of laptop time.

MedGemma also passed the answer, rating, repeat and fast-method checks. It missed the 4-bit check, described next. Qwen3-VL and Gemma 3 passed all their technical checks. The 4-bit check was only run for MedGemma, the main model.

**Written exception, for the author to accept at Gate A.** The 4-bit check applies to each language model, but it was not run for Qwen3-VL or Gemma 3.
- **Qwen3-VL** stays as an **exploratory** comparison. It has no part in the four main tests. Its results are called results for the 4-bit Qwen3-VL, and the paper says that its distance from the full model is unknown. The paper also reports that it passed only on the real mix, and that this mix was chosen after its result was seen.
- **Gemma 3** was dropped for accuracy, so only its reported quick-test result is affected.

**MedGemma, 4-bit against 16-bit, 100 X-rays: missed for one finding of four**

| Finding | Rank agreement (95% range) | AUROC 4-bit | AUROC 16-bit | 0.95 or more |
|---|---|---|---|---|
| Enlarged heart | 0.975 (0.955 to 0.984) | 0.955 | 0.949 | Yes |
| Effusion | 0.960 (0.922 to 0.980) | 0.865 | 0.854 | Yes |
| Atelectasis | 0.986 (0.974 to 0.990) | 0.772 | 0.775 | Yes |
| Pneumothorax | 0.932 (0.886 to 0.956) | 0.857 | 0.857 | **No** |

- **The rule was unclear.** It did not say whether each finding or the average must reach 0.95. The average is 0.963. We noticed this only after seeing the numbers, so we use the stricter reading and record a miss. The check is not repeated to get a better number.
- **What it means.** The compressed model orders some pneumothorax X-rays differently from the original. On these 100 X-rays it separates sick from healthy about as well, but 100 X-rays cannot show that the gaps between patient groups are the same.
- **Rounding is an unlikely cause.** Rounding in the 4-bit model moves pneumothorax scores by about 3% of their spread. The 4-bit and 16-bit versions differ by about 24%, after removing the average shift. So the miss looks like a real effect of compressing the weights. Rounding in the 16-bit version itself was not measured.
- **What we do (recommended, the author confirms with the phase 2 summary).** Follow the plan under "Main risks": continue, and report every result as a result for the 4-bit model. Every step, including the cut-offs, uses the 4-bit scores, so the study is consistent in itself. It does not automatically apply to the 16-bit model.
- **Smaller 16-bit model.** Considered and not used: the other small medical models we checked were trained on NIH X-rays.
- **Pneumothorax stays in the two sex tests**, as planned. It was never in the age tests. Removing it now would be a choice made after seeing results. Instead, tests 1 and 2 are also reported without it. This is fixed before the main run and before any result by sex or age. If the two versions disagree, the paper says so and does not claim a firm sex gap.
- **Wording for the paper:** "All results are for MedGemma 1.5 4B loaded in 4-bit form. On 100 X-rays, rank agreement with the 16-bit model was 0.975 for cardiomegaly, 0.960 for effusion, 0.986 for atelectasis and 0.932 for pneumothorax. Our preset mark was 0.95, but the rule did not state whether it applied to each finding or to their average (0.963). We applied it to each finding and report pneumothorax as a miss. The sex comparisons are therefore also reported without pneumothorax. The findings may not carry over to the 16-bit model."

**Note on arithmetic (added 25 December 2026, about 10:55 UTC).** This is separate from the 4-bit weights. It is about how exactly the laptop calculates with them.

- **What happened.** Gemma 3 narrowly missed the fast-method check on 10 X-rays (agreement 0.988, needs 0.99). In 32-bit arithmetic the fast and the ordinary method gave identical scores on 2 X-rays, so the fast method has no fault. The difference is rounding in 16-bit arithmetic.
- **What it showed.** Both 16-bit methods were about 1.1 away from the 32-bit scores, 44% of Gemma's spread between X-rays, but only 0.2 from each other. The fast-method check cannot see rounding that both methods share, so passing it did not prove that MedGemma or Qwen3-VL is exact enough.
- **The rule, fixed before MedGemma and Qwen3-VL were measured.** On 40 X-rays, each arithmetic is compared with full 32-bit. It passes if rank agreement is 0.99 or more over all single-wording scores, the error of the mean score is at most 10% of the spread over all five findings together, and no single finding has an error above 20% of its own spread.
- **Which one is used.** The first that passes, in this order: 16-bit; 32-bit for the part that reads the picture; 32-bit everywhere except inside the 4-bit layers; full 32-bit. Models may differ, because each is shown to be close to its own 32-bit scores.
- **If MedGemma changes,** its technical checks, its 2,000 X-rays and the 4-bit comparison are repeated once in the new arithmetic, with 0.95 needed for each finding. The new results decide, and the old ones are still reported. If it does not change, nothing is repeated.
- **Run:** `python diagnose_fast.py --model medgemma`, then `qwen` and `gemma`.
- **MedGemma's result: 16-bit passes, so nothing is repeated.** Rank agreement 0.9993 and error 2.0% of the spread. The worst finding is pneumothorax, at 2.9%. 
- **Qwen3-VL's result: 16-bit passes.** Rank agreement 0.9984 and error 6.9% of the spread, about 3.5 times MedGemma's. The worst finding is pneumothorax, at 7.8%. For effusion, atelectasis and lung opacity, the rank agreement of the averaged score is 0.988 to 0.990, just under 0.99. The rule uses the single-wording scores, so the pass stands, and the paper reports both.
- **Gemma 3's result: full 32-bit.** The 16-bit scores had an error of 45% of the spread, so its 2,000 X-rays were scored in full 32-bit.

**Earlier results, made with the old question set** (before all questions ended with "Reply with one word, yes or no."). Kept for the record; for Qwen3-VL the table with the final questions decides. As there, each value is the average over all five wordings, on the real mix, with the test mix in brackets.

| Model | Effusion | Enlarged heart | Pneumothorax | Atelectasis | Real mix | Test mix |
|---|---|---|---|---|---|---|
| Qwen3-VL | 0.866 (0.828) | 0.834 (0.774) | 0.755 (0.682) | 0.745 (0.660) | **Pass, 4 of 4** | Fail, 2 of 4 |
| DenseNet | 0.831 (0.795) | 0.697 (0.632) | 0.659 (0.595) | 0.720 (0.642) | **Fail, 2 of 4** | Fail, 1 of 4 |

All technical checks passed for both models.

**DenseNet under the preset rule:** it failed, so it is dropped as a comparison model and phase 3 does not run it. Its pilot result is still reported. Phase 5 then cannot say whether a gap is special to VLMs, only whether it differs between MedGemma and Qwen3-VL. This is Claude's recommendation, shown to the author in the phase 2 summary.

**If it fails**

| Failure | Action |
|---|---|
| One finding is weak | Drop that finding and say so in the paper |
| A comparison model fails | Drop that model, but keep at least two VLMs |
| MedGemma fails | Stop and tell the author. Try the best single wording on new pilot patients, or change the main model |
| MedGemma's main run would take over 40 hours | Reduce the healthy patients (weighted back in the analysis) and keep every sick patient |

## Phase 3. Main run

**Status: done on 27 December 2026. Every X-ray is scored and every automatic check passed.** Full results: `phases-1-to-3-report.md`.

| Finding (NIH) | MedGemma, main run | Quick test | Qwen3-VL, main run | Quick test |
|---|---|---|---|---|
| Enlarged heart | 0.921 | 0.935 | 0.815 | 0.833 |
| Effusion | 0.903 | 0.905 | 0.864 | 0.866 |
| Atelectasis | 0.812 | 0.821 | 0.742 | 0.746 |
| Pneumothorax | 0.767 | 0.811 | 0.761 | 0.756 |

MedGemma's pneumothorax passes the 0.05 rule narrowly. The quick test had only 107 sick patients, so sampling variation is plausible, but the cause is not established. The paper uses 0.767 (all patients) and shows 0.755 (patients who were not in the quick test) beside it.

**Qwen3-VL's 4,000 patients without a finding** were checked with `sample_check.py`. They are one simple random draw from all 25,294, and the 1,000 of the quick test are the first 1,000 of that same random order. So every patient had the same chance (15.8%), and the weight 25,294 / 4,000 = 6.3235 is right.

**Goal:** save the scores of every model for its study patients.

**Steps**
1. Freeze `settings.py` and note the date. Nothing in it changes after this point without a written reason.
2. Score the X-rays each model needs. The author's laptop does all the work, so the comparison models get a smaller sample:

| Model | X-rays | Why |
|---|---|---|
| MedGemma (main) | all 45,217: NIH and RSNA together, then TAIX-Ray | The four main tests, the correction and the second hospital all rest on it |
| DenseNet | none, because it failed phase 2 | See the phase 2 result |
| Gemma 3 | none, because it failed phase 2 | See the phase 2 result |
| Qwen3-VL | every sick NIH patient plus 4,000 healthy ones (under 9,000) | Only used in phase 5. Miss and rescue rates depend on sick patients, so none of those are lost. Healthy patients are weighted back to their true share |

3. The program writes one line per X-ray. If the laptop sleeps or restarts, the same command continues where it stopped.
4. Run the completeness check.

**Run:** `python phase3_run.py --model medgemma --try 5` (a short test that saves nothing for the study), `python phase3_run.py --model medgemma`, then the same two for `qwen`, and `python phase3_run.py --check`

**Time:** about 21 hours for MedGemma (45,217 X-rays at 1.67 seconds) and 5 hours for Qwen3-VL (8,030 at 2.25 seconds), so about 26 hours. In shorter tests both were slower at times, so it could take up to about 33 hours. The laptop must be plugged in and open. The program asks Windows not to sleep while it runs, without changing any setting. It can be paused at any time.

**What you get:** `scores_<model>_nih.csv`, `scores_<model>_taix.csv` (main model only), `phase3_check.csv`.

**Pass rules:** no missing or duplicate scores; yes/no probability still at least 80%; NIH AUROC within 0.05 of the quick test for each finding. A larger drop means a fault to find, not a result to report.

## GATE A (end of stage 1)

**How each stage ends (the author, 25 December 2026):** phases 1 to 3, 4 to 6 and 7 to 8 each run as one block. At the end the author gets one set of results, checks it elsewhere, and approves it before the next block starts. The results file explains itself, lists every pass, miss and change to the plan, and holds only summary numbers, no patient-level data.

- [x] Phase 1 checks pass on the re-run
- [x] At least one other VLM passes phase 2 (Qwen3-VL)
- [x] MedGemma passes phase 2, with **exception 1, accepted by the author on 27 December 2026:** it passed every check except the 4-bit one (pneumothorax). The outside review would accept this, with claims limited to 4-bit MedGemma.
- [x] **Exception 2, accepted by the author on 27 December 2026:** the 4-bit check was not run for Qwen3-VL and Gemma 3
- [x] The rules of phase 4 and the pass rules of phase 6 are frozen (27 December 2026, `rules.py`)
- [x] Qwen3-VL's sample is shown to be random
- [x] Phase 3 is complete for every model that passed
- [x] `settings.py` is frozen (unchanged since 25 December 2026, fingerprint eeb5ceb9c972)
- [x] **the author approves starting stage 2** (27 December 2026)

---

# Stage 2: Main science

The functions for this stage are written and tested on made-up data (`rules.py`, `fair_abstention.py`). Where the two differ, `rules.py` counts. The scripts that join them to the real scores are written when Gate A is approved, following the plan below.

## Phase 4. Fairness audit (RQ1)

**Status: done on 27 December 2026. No gap was shown in the four main tests** (corrected p from 0.28 to 0.42). Exploratory warning sign: more silent misses in women with pneumothorax. Full results: `phases-4-to-6-report.md`.

**Goal:** measure who is still missed after abstention, under the rule people normally use.

**These rules were frozen on 27 December 2026, before any result by sex or age was calculated.** They are in `rules.py`, which is tested. If the text and the code ever differ, that is a fault: stop and report it.

**Step 1. Folds.** Phase 1 put every patient in one of five folds and saved it in `nih_study.csv`. Within each of the six sex-by-age cells, patients were shuffled (seed 20261225) and dealt out in turn, so each fold has the same mix. The folds do not change again.

**Step 2. The usual rule (group-blind abstention).** For each finding and each fold, using only the other four folds:

1. **Cut-off:** the highest score of a sick patient that still leaves at least 80% of the sick patients at or above it. A score below the cut-off is a miss. A score equal to it counts as caught.
2. **Referral range:** the smallest distance from the cut-off that holds at least 20% of all patients. Everyone at or inside that distance is referred.
3. **Ties:** patients with the same score always get the same decision, so ties can lift the share a little above 80% or 20%, never below. This is measured in the four folds. In the held-out fold the shares can differ by chance, and the real ones are reported.
4. **Held-out fold:** inside the range goes to a doctor. Otherwise, below the cut-off is "absent" and above it is "present".

**Step 3. Outcomes for one group.** For each finding f:

```
M0(f) = sick patients below the cut-off / all sick patients        missed without referral
M1(f) = sick patients called "absent"   / all sick patients        silent miss rate
w(f)  = sick records of finding f / sick records of all findings, both groups together

combined M0 = sum of w(f) x M0(f)
combined M1 = sum of w(f) x M1(f)
combined rescue rate = 1 - combined M1 / combined M0
```

- **Rescue comes from the combined misses.** It is not an average of the rescue rates per finding. Those averages would be unstable when a group has few misses. They are listed per finding as extra information only.
- **The weights are the same for both groups** and are worked out once, on the real patients. They stay fixed in the resamples.
- **A patient with two findings counts once for each.** The tests are therefore about findings missed, and the paper says so. The resampling below keeps such records together.
- **Zero misses.** If a group has no misses for one finding, that finding adds zero. If its combined M0 is zero, its rescue rate does not exist: it is not set to 0% or 100%.

**Step 4. The four main tests,** on MedGemma and NIH only:

| | Silent miss gap | Rescue gap |
|---|---|---|
| Women minus men (4 findings) | Test 1 | Test 2 |
| 65+ minus 18-39 (3 findings, no pneumothorax) | Test 3 | Test 4 |

A **positive silent miss gap** means women, or older patients, are missed more often. A **negative rescue gap** means they are rescued less often. Both directions are tested.

**Step 5. Uncertainty.**

1. **10,000 resamples of whole patients.** Patients are drawn with replacement inside each cell of sex, age group and fold. A patient's scores and labels for all findings stay together.
2. **Every resample sets its own cut-offs and referral ranges** and is judged by the same rotation. The intervals therefore include the uncertainty of the rule itself. A copy of a patient stays in that patient's fold, so nobody is on both sides.
3. **Intervals:** the 2.5th and 97.5th percentiles of the resampled gaps. Intervals of 98.75% are also shown; those hold for all four tests at the same time.
4. **Two-sided p-value:** 2 x (1 + the smaller of the number of resampled gaps at or below zero and at or above zero) / (10,000 + 1), and never above 1.
5. **Holm's method** for the four p-values, at 5%.
6. **If a rescue rate does not exist in a resample,** that resample is left out of that test and the share left out is reported. If it is over 1%, or the real value does not exist, the test is called "cannot be estimated" and enters Holm's method with p = 1.

The number of resamples was 2,000 in earlier versions of this plan. It is now 10,000, because the 98.75% intervals depend on the outer 0.6% of the resamples.

**Step 6. What may be claimed.**

- **A gap** is claimed only if its Holm-corrected p-value is below 0.05.
- **No margin is set, so no result will be called "fair", "equal" or "equivalent".** Without a clear gap, the paper says "no gap was shown" and gives the estimate and its interval, and with it the largest gap the data still allow.
- We chose this over a margin because no clinical source tells us which gap is harmless, and because the age groups are too small to prove a narrow one.
- Everything outside the four tests is labelled exploratory.

**Step 7. Planned repeats of the main tests** (checks, they do not replace the main results):

| Repeat | How |
|---|---|
| Sex tests without pneumothorax | Same method, three findings. If the conclusion changes, the paper says that the sex result depends on pneumothorax and claims no firm sex gap |
| All four tests without the SLAKE patients | `slake_match.py` finds them (see phase 2). The whole method is run again on the other patients, with the same folds |
| All four tests without the 2,000 quick-test patients | Same method |

**How sure can these tests be?** They were tried on made-up studies with our real patient numbers and MedGemma's overall accuracy. Apart from the patient counts, nothing by sex or age was used:

| | Sex, silent miss gap | Sex, rescue gap | Age, silent miss gap | Age, rescue gap |
|---|---|---|---|---|
| **No real gap** (400 studies): a gap reported by mistake, p < 0.05 | 2.0% | 2.2% | 2.0% | 1.0% |
| No real gap: the 95% interval holds the true value | 97.8% | 97.5% | 97.0% | 98.3% |
| Usual half-width of the 95% interval, in points | 1.9 | 6.6 | 3.0 | 10.8 |
| Gap found in about 80% of studies, before correction (estimate) | 2.6 | 9 | 4 | 15 |
| Same, at Holm's strictest step (estimate) | 3 | 11 | 5 | 18 |
| **With a real gap built in** (160 studies): its size in points | +5.9 | -4.7 | +8.7 | -6.2 |
| The gap is found, p < 0.05 | 100% | 21% | 100% | 17% |
| The 95% interval holds the true gap | 98.8% | 94.4% | 94.4% | 99.4% |

- **The tests do not cry wolf.** Without a real gap, at least one of the four was claimed after Holm's correction in 1.3% of studies, where 5% is allowed. The tests are therefore somewhat cautious.
- **Silent miss gaps are measured well. Rescue gaps are not:** a real rescue gap of about 5 or 6 points was missed in about 4 of 5 studies. "No gap was shown" for rescue must never be read as "no gap".
- These runs used 399 or 299 resamples per study to save time (`simulate_rules.py`). The scores were drawn from bell curves, so real scores can behave somewhat differently.


The age tests rest on few patients. The age groups have 849 (18-39) and 907 (65+) sick records over three findings, and some patients count more than once. With a 20% miss rate, enlarged heart gives only about 35 and 31 misses. **The rescue gap by age is therefore a rough estimate,** and the paper says so next to the number.

**Step 8. Also reported**

- Per group: AUROC, share referred (sick and healthy separately), false alarms, miss rate among answered cases, and the counts behind every rate.
- **Total workload:** the share of patients referred for at least one finding, and referrals per patient, overall and by group. A 20% share per finding adds up: in the made-up studies about 57% of patients were referred for at least one of the four findings.
- Exploratory: referral shares from 0% to 50%; Qwen3-VL on its weighted sample; sex and age combined (descriptive only).

**What you get:** main results table, a chart of gaps with intervals, and curves of silent misses against referrals by group.

**Pass rule:** every main test has an interval or is marked "cannot be estimated", and all reported numbers can be re-created from the saved scores.

## Phase 5. Explain (RQ2, RQ3)

**Status: done on 27 December 2026.** No main gap was clear, so no "share explained" was calculated.

**Goal:** find out why any gap happens.

| Test | How | What it tells us |
|---|---|---|
| A. Shifted scores | Remove the average score difference between groups' sick patients, then measure the gap again | How much of the gap comes from one cut-off meeting shifted scores |
| B. Own cut-off | Give each group its own cut-off at 80% sensitivity | Whether the shared cut-off is the cause |
| C. Different X-rays | Weight patients so groups have the same mix of view (standing PA or bedside AP) and number of other findings | Whether the gap is really about how or whom we image |
| D. Kind of score | Repeat phase 4 with one wording, the 1-to-5 rating, and disagreement between wordings | Whether the choice of confidence score matters (RQ3) |
| E. Other model | Compare MedGemma with Qwen3-VL | Whether the same gap appears in a second model family. It cannot show what medical training does |

Test A gives the "share explained" = 1 - (gap after / gap before), with an interval. It is only calculated for gaps with a Holm-corrected p-value below 0.05, because dividing by a gap near zero is meaningless.

**Details, fixed on 27 December 2026 before phase 4 was run** (`variants.py`, `phase5_explain.py`). All of phase 5 is exploratory.

- **A.** In the four training folds, each group's average score among its sick patients is moved to the same value. The whole group moves, also its healthy patients. For age, all three age groups are moved.
- **B.** One cut-off per group, but one referral width for everybody, still 20% of all patients.
- **C.** Sick patients are weighted to the same mix in both groups: 2 views x (0, 1, or 2 or more other NIH labels), so 6 kinds. The target is the mix of both groups together. The cut-offs do not change.
- **D.** Wording 1 alone; the rating from 1 to 5; and the usual cut-off with referral of the 20% whose five wordings disagree most (standard deviation).
- **E.** Qwen3-VL on its weighted sample, next to MedGemma on exactly the same patients.
- Each version is compared with the usual rule on the same 2,000 resamples, which gives an interval for the change in the gap.

**Caution for the paper:** these tests show what the gap depends on. They do not prove a biological or social cause.

**What you get:** one table of the gap before and after each test, and one figure of score distributions by group.

**Pass rule:** every gap from phase 4 with a corrected p-value below 0.05 has been through tests A to C. "Unexplained" is an acceptable answer.

## Phase 6. Correct (RQ4)

**Status: done on 27 December 2026. Rule 1 (safety) passed, rule 2 (cost) and rule 3 (better than equal referrals) failed.** Our band refers 52.8% per finding.

**Goal:** test the proposed method, the **worst-group band**.

**The idea.** Find, for each group, how low a score must be before calling "absent" is safe, then use the strictest limit for everyone. Groups are needed only when setting the rule. In use, nobody has to tell the model the patient's sex or age.

**Algorithm (per finding, on four folds, judged on the fifth)**

```
targets: silent misses at most 10%, automatic false alarms at most 20%, confidence 95%
the 5% risk is shared over groups x 2 error types x findings

for each group g:
    low[g]  = highest score limit with at most 10% of g's sick patients below it
    high[g] = lowest score limit with at most 20% of g's healthy patients above it
              (both from exact binomial limits, so no bell-curve assumption)

lower = min(low)      upper = max(high)
score < lower -> "absent"     score > upper -> "present"     otherwise -> doctor
```

**Which groups are protected.** The main version protects all five groups (women, men, 18-39, 40-64, 65+) for enlarged heart, effusion and atelectasis, and women and men for pneumothorax. That makes **17 pairs of group and finding**. The 5% risk is shared over 17 pairs x 2 error types, so 34 limits. A limit then needs at least 62 sick patients in the four folds, and every pair has more. Versions for sex alone and age alone are exploratory.

**Compared with**

| Rule | Why |
|---|---|
| No abstention | Baseline |
| Group-blind, 20% referred | Usual practice |
| **Group-blind with the same number of referrals as our band** | The fair fight: shows whether we win by being smarter or just by referring more. Its referral share is copied from our band in the four folds, per finding |
| Separate band per group | Best case, but needs the patient's sex and age in use. Each patient gets the stricter of the limits of their own sex and own age group |
| **Worst-group band** | Our method |

**Pass rules** (rule 1 was replaced on 27 December 2026; see the note below)

1. **Safety is shown for every group.** For each of the 17 pairs, the exact one-sided upper limit of the silent miss rate in the held-out patients is at most 10%. All 17 limits hold together with **about** 95% confidence (each at 1 - 0.05/17, Clopper-Pearson). It is approximate, because five rules from overlapping training folds are pooled. The result is about the method, not about one fixed rule. A firm safety claim for a single fixed rule needs an independent evaluation.
2. **Cost.** The share referred, averaged over the four findings, is at most 30% (10 points above the usual 20%).
3. **Better than simply referring more.** The highest combined silent miss rate among the five groups (three shared findings) is lower than under the group-blind rule with equal referrals, and the 95% interval of that difference excludes zero. The resampling is the same as in phase 4.

Each pair also gets one of three verdicts: **shown** (upper limit at most 10%), **broken** (lower limit above 10%), or **not shown** (in between). The sentence "every group stays at or below 10%" is only allowed if all 17 are shown. The same limits are reported for automatic false alarms against 20%.

**Total workload** is always reported next to safety: the share of unique patients referred for at least one finding, and referrals per patient.

**Why rule 1 was replaced.** The old rule passed unless an interval lay wholly above 10%, so an interval of 8% to 16% would have passed. That cannot support a claim that the rate is 10% or less.

**Expected result, written down before the run.** In made-up studies with our patient numbers and MedGemma's overall accuracy, safety was shown for all 17 pairs in about 8 of 10 studies. But the band referred 43% to 50% per finding, and about 9 of 10 patients for at least one finding. **So rule 1 will probably pass and rule 2 will probably fail.** The main cause is the model's accuracy: for a finding with an AUROC near 0.77, about 40% of patients lie between a safe "absent" and a safe "present". The targets stay as they are. Loosening them now, to get a pass, would make the result worthless.

**If it fails:** for rule 1, "broken" means a fault or a broken assumption, so stop and look; "not shown" is reported as such, and no safety claim is made. Rule 2 or 3 is a real finding. The paper becomes an audit with an honest cost-of-safety result, and a target of 15% may be shown as exploratory.

**What you get:** a table of all rules by group with the upper limits, a chart of safety against doctor workload, and the final rule saved as a small file.

## GATE B (end of stage 2)

- [x] Four main tests reported with intervals and corrected p-values
- [x] Every gap with a corrected p-value below 0.05 examined in phase 5
- [x] Patients referred for at least one finding reported for every rule
- [x] Phase 6 rules judged pass or fail, without changing the targets afterwards
- [x] Main numbers re-created from scratch by a second run
- [x] **the author approves starting stage 3** and the paper's main message (27 December 2026, with new wording, see phase 8)

---

# Stage 3: Prove and publish

## Phase 7. Second hospital and label check (RQ5)

**Status: parts A and B done on 27 December 2026.** The 16-bit check ended at 17:54 the same day: the pneumothorax difference persists at 16-bit (9.6 points before referral, 1.9 to 16.7), and compression changed its size (−5.7 points, −10.4 to −0.2). All numbers are in `reports/phases-7-and-8-report.md`.

| Part | Result |
|---|---|
| A1. Unchanged NIH rule in Aachen | All three pass rules met: 10 of 10 pairs shown, 29.3% referred per finding, 0.7% against 3.0% silent misses with equal referrals. **But automatic false alarms were 37.1%, above the 20% target in all 10 pairs** |
| A2. Tuned on all local patients | Rule 1 failed narrowly (9 of 10 pairs), rule 2 failed (37.8% referred), rule 3 passed. False alarms 14.4%, within the target |
| A3. Small local samples | Silent misses stayed low with 100 patients per age group, but 54% to 65% were referred |
| B. Radiologist labels | No gap shown. The same scores with NIH software labels show three of four gaps. All three pass rules met in RSNA |

**What the plan missed:** the three pass rules do not include false alarms, although the band has its own target for them. The rules were not changed afterwards. The report shows the broken target next to every pass.

**Added after the results were seen** (`phase7_posthoc.py`): our band against a "pooled band" with the same two limits but no groups. It is exploratory and marked as such in the report and the paper.

### The frozen NIH rule

Made once from all 29,324 NIH study patients on 27 December 2026 at 14:05 Indian time, before any test on TAIX-Ray. Scores are log-odds, averaged over the five wordings.

| Finding | Usual rule: cut-off | Usual rule: refer within | Our band: absent below | Our band: present above |
|---|---|---|---|---|
| Enlarged heart | 3.587666 | 5.620388 | -3.134714 | 4.754178 |
| Pleural effusion | -2.356436 | 3.340304 | -6.992326 | -1.238522 |
| Atelectasis | 3.744726 | 1.487358 | 0.194524 | 7.840592 |
| Pneumothorax | -7.274016 | 0.273934 | -8.382482 | -5.713606 |

File `phase6_final_rule.json`, SHA-256 `58e4475f8a2cced9...`. `phase7_freeze.py` stops if the laptop's file differs from this table, and `phase7_transfer.py` does not start without the frozen file.

NIH has no lung opacity label. For that secondary finding, the rule is made in the same way from all RSNA patients, during the freeze step and before TAIX-Ray is read.

### Part A. Second hospital (TAIX-Ray, Aachen)

These are bedside X-rays from intensive care: older, sicker patients. This is a hard test, chosen on purpose.

**A1 and A2 to A3 are always reported separately: the unchanged rule first, then anything fitted in Aachen.**

| Part | What is done |
|---|---|
| **A1. Unchanged rule** | The table above is applied as it is, with nothing fitted. Because it is one fixed rule tested on new patients, its safety limits do not have the overlapping-folds problem of phase 6 |
| **A2. Full local re-tuning** | The methods of phases 4 and 6 are repeated on TAIX-Ray with its own five folds |
| **A3. Small local samples** | The rules are made again from 100, 200 or 300 sick and as many healthy patients per age group, and judged on everybody else, 200 times. Where a group is too small, at least 50 patients are left for testing, so ages 18-39 give fewer (at most 69 for enlarged heart) |
| **A4. Other label meanings** | A1 repeated with "present" as grade 3 or more (grades 1 and 2 left out), and with grade 1 counted as absent |

1. **Main findings:** enlarged heart and pleural effusion. Atelectasis and lung opacity are secondary.
2. **Safety:** 10 pairs (2 findings, 5 groups), exact limits holding together at 95%. The secondary findings are a separate family of 10.
3. **Pass rules, the same as in phase 6:** all 10 pairs shown at 10% or less; at most 30% referred per finding; worst-off group better than the usual rule with equal referrals, interval below zero. For A1, the comparison rule keeps the NIH cut-off and refers as many Aachen patients as our band does. That uses Aachen's scores but no labels.
4. **Group gaps:** the four comparisons of phase 4 under the usual rule, over the two main findings, 10,000 resamples, Holm corrected inside each part. They support the NIH tests and do not replace them.
5. **Referrals are counted over all patients**, including grade 1, because a hospital does not know the grade beforehand. Ages 80+ are shown as an extra.

**Answers:** does the rule travel, and if not, how many local patients does a hospital need?

### Part B. Label check (RSNA)

NIH labels were extracted from reports by software. RSNA lung opacity was read from the X-rays by radiologists.

1. **B1:** repeat phases 4 and 6 on RSNA lung opacity, using radiologist readings as the truth (11,661 patients, 1,420 sick; 5 pairs).
2. **B2:** repeat the tests on the same patients and scores with NIH's nearest labels (infiltration, consolidation, pneumonia), and measure by sex and age how often the two disagree. They are related but not identical findings, so this is a check for **uneven** errors, not a score for NIH.
3. **B3:** add made-up label errors to one NIH group at a time, and find how many would create or hide a gap. Two kinds: healthy patients labelled sick, and hard cases (sick, below the cut-off) that lost their label. Shares from 2% to 40%, 30 random draws each.

**Pass rule:** both parts reported, including failures. If radiologist labels reverse the NIH conclusion, the paper leads with the radiologist result.

### Extra: pneumothorax at 16-bit (exploratory)

TAIX-Ray and RSNA have no pneumothorax label, so neither can confirm the phase 4 warning sign. This check only asks whether it is an effect of 4-bit compression.

1. Score all 433 NIH patients with pneumothorax and 1,000 random patients without it, with 16-bit weights. The 1,000 are weighted back to their true number, because the 20% referred depends on them.
2. Compare 4-bit and 16-bit on the same patients and the same 2,000 resamples: misses before referral, silent misses, rescue and AUROC, women against men.
3. **Reading, fixed now:** the difference *persists* if the 16-bit gap in misses before referral has a 95% interval above zero. Compression *changed* it if the interval of the difference between the two versions excludes zero. Neither result confirms the finding in new patients.

**Run:** `phase7_freeze.py`, `phase7_transfer.py`, `phase7_labels.py`, `phase7_precision.py`, `stage3_verify.py`

## Phase 8. Write paper

**Status: first draft written on 27 December 2026** (`paper/paper-draft.md` and the Claude Doc). Still to do: read the references marked "not read in full", fill in the two reporting checklists, ethics letter, code repository, authors and funding.

**Main message, approved at Gate B:** "The proposed rule met the prespecified silent-miss target across all 17 group-finding pairs in NIH cross-validation. It referred 95.5% of patients for at least one finding and showed no clear advantage over a simpler rule at equal referral volume. The four primary comparisons detected no overall sex or age gap, while an exploratory analysis identified a possible sex disparity in pneumothorax."

This text covers NIH only. The draft adds the second hospital and the labels; the author still has to approve that extension.

**Order:** methods, results, discussion, introduction, abstract.

| Item | Content |
|---|---|
| Table 1 | Patients by dataset, sex and age |
| Table 2 | Main tests: silent miss and rescue gaps |
| Table 3 | Rules compared (phase 6) |
| Figure 1 | Study design and patient flow |
| Figure 2 | Silent misses against referrals, by group |
| Figure 3 | What explains the gap |
| Figure 4 | Safety against doctor workload |
| Figure 5 | Second hospital: unchanged and re-tuned rule |
| Table 4, Figure 6 | Added: the same patients with two sources of labels |
| Supplement | All models, wordings, grades and sensitivity checks |

**Before submission**
1. Repeat the search for new rivals. The closest one so far is [PecMan](https://arxiv.org/abs/2604.26991), which studies fair hand-over to doctors with ordinary classifiers. Our claim stays narrow: generative VLMs, and who is still missed after abstention. Also cite [this 2026 audit](https://arxiv.org/abs/2608.07550) of MedGemma and two other VLMs across three hospitals. From the summary I read, it covers neither abstention nor patient groups.
2. Check every reference and every number against its source file.
3. Fill in the STARD-AI and TRIPOD+AI reporting checklists.
4. Credit the data. NIH asks for a link to its [download site](https://nihcc.app.box.com/v/ChestXray-NIHCC), thanks to the NIH Clinical Center, and a citation of the 2017 paper. TAIX-Ray is CC BY 4.0. RSNA needs its [dataset paper](https://doi.org/10.1148/ryai.2019180041).
5. Ask the university whether an ethics exemption letter is needed for public data.
6. State how AI was used, following the journal's policy. The author checks the science, edits the text and is responsible for it.
7. Publish the code and summary tables, never the X-rays or patient-level tables.

---

# Reference

## Settings, frozen at Gate A

| Setting | Value | Type |
|---|---|---|
| Age groups | 18-39, 40-64, 65+ | set from phase 1 counts |
| Folds | 5 | usual choice |
| Sensitivity at the cut-off | 80% | our choice |
| Usual share referred | 20% | our choice |
| Silent miss limit | 10% | our choice, ask a radiologist |
| Automatic false alarm limit | 20% | our choice, ask a radiologist |
| Confidence | 95% | usual choice |
| Extra referrals allowed | 10 points | our choice |
| Resamples | 10,000 (2,000 before version 1.13) | our choice, see phase 4 |
| Fairness margin | none, so no claim of equality | our choice |
| Limits in phase 6 | 17 pairs of group and finding, together at 95% | our choice |
| Seed | 20261225 | fixed |

## Files

| File | Phase | Status |
|---|---|---|
| `settings.py`, `data.py` | all | written, tested |
| `phase1_prepare.py` | 1 | run on the real data |
| `check_gpu.py`, `infer.py`, `probe_wording.py`, `diagnose_fast.py`, `phase2_pilot.py` | 2 | written; run on the laptop |
| `phase3_run.py` | 3 | written; tested without a real model |
| `rules.py` | 4 to 7 | the frozen rules and tests, tested on made-up data |
| `sample_check.py` | 3 | run on the laptop, passed |
| `simulate_rules.py` | before 4 | made-up studies for the rules, run in the cloud workspace |
| `slake_match.py` | start of 4 | run on the laptop; missed its own test, see phase 2 |
| `fair_abstention.py` | 4 to 7 | core functions, tested on made-up data |
| `slake_confirm.py` | start of 4 | run on the laptop, passed |
| `variants.py`, `phase4_audit.py`, `phase5_explain.py`, `phase6_correct.py`, `stage2_verify.py` | 4 to 6 | run on the laptop, both calculations agree |
| `frozen_nih_rule.json`, `phase7_freeze.py`, `phase7_transfer.py`, `phase7_labels.py`, `phase7_precision.py`, `stage3_verify.py` | 7 | run on the laptop; tested before on made-up patients (`test_stage3.py`) |
| `phase7_posthoc.py` | 7 | written after the phase 7 results, run on the laptop |
| `paper_figures.py` | 8 | draws the six figures from the summary files, in the cloud workspace |
| `test_pipeline.py`, `test_rules.py`, `make_test_data.py` | checks | written, passing |

## Main risks

| Risk | Early sign | Plan |
|---|---|---|
| 4-bit loading changes the answers | Phase 2 agreement under 0.95 (**happened for pneumothorax, 0.932**) | Report the results as results for the 4-bit model, show the difference on the 100 X-rays, and consider a smaller model that fits in 16-bit |
| Model too weak on NIH | AUROC under 0.70 | Drop weak findings, or change the main model |
| NIH labels are wrong in uneven ways | Phase 7 part B | Lead with the radiologist-read results |
| Rescue gap too small to detect | Wide intervals in phase 4 | Report the interval, claim no equality, and lead with silent misses |
| The safe rule refers too many patients | Already seen in made-up studies (43% to 50% per finding) | Report it as the cost of safety. Do not loosen the targets |
| Someone publishes first | New search before Gate B and before submission | Narrow or shift the claim |

## What only the author can do

1. Accept the terms for [MedGemma 1.5](https://huggingface.co/google/medgemma-1.5-4b-it) and [Gemma 3](https://huggingface.co/google/gemma-3-4b-it) on Hugging Face, then sign in once on the laptop.
2. Approve Gate A and Gate B.
3. If possible, find a radiologist to judge the 10% and 20% limits.
