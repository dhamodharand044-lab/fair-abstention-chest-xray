"""Phase 7, step 1: freeze the rules before any second-hospital result. A few seconds.

    python phase7_freeze.py

frozen_nih_rule.json holds the NIH thresholds as published in the plan. This checks that the
laptop's file still says the same, and adds one rule for lung opacity, which NIH does not label:
made in the same way from the RSNA patients, for the secondary results. It reads nothing from
TAIX-Ray. phase7_transfer.py will not start without its output.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import rules as R
import settings as S
from phase6_correct import quick_limit

PUBLISHED = Path(__file__).resolve().parent / "frozen_nih_rule.json"


def rsna():
    """RSNA patients with the mean score for lung opacity as `s`."""
    t = pd.read_csv(S.WORK / "rsna_study.csv", dtype={"image_id": str, "patient_id": str})
    raw = pd.read_csv(S.WORK / f"scores_{S.MAIN_MODEL}_nih.csv", dtype={"image_id": str})
    raw["s"] = raw[[f"Lung opacity|{i}" for i in range(len(S.PROMPTS))]].mean(axis=1)
    m = t.merge(raw[["image_id", "s"]], on="image_id", validate="one_to_one")
    assert len(m) == len(t), "a study patient has no score"
    return m


def groups_of(t):
    return {"Women": (t.sex == "Female").to_numpy(), "Men": (t.sex == "Male").to_numpy(),
            **{a: (t.age_group == a).to_numpy() for a in S.AGE_NAMES}}


def one_rule(s, sick, well, groups, pairs):
    """The usual rule and the worst-group band from all patients given."""
    risk, cut = 0.05 / (2 * pairs), R.cut_off(s[sick])
    return {"usual_cut_off": float(cut), "usual_half_width": float(R.half_width(s, cut)),
            "band_low": min(quick_limit(s[sick & g], R.SAFE, risk) for g in groups),
            "band_high": max(-quick_limit(-s[well & g], R.FALSE_ALARMS, risk) for g in groups)}


def main():
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    raw = (S.WORK / "phase6_final_rule.json").read_bytes()
    if json.loads(raw) != published["rule"]:
        raise SystemExit("STOP: the laptop's NIH rule is not the published one")
    t = rsna()
    y = t["Lung opacity"].to_numpy() == 1
    extra = one_rule(t.s.to_numpy(), y, ~y, list(groups_of(t).values()), 5)
    note = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "nih_file_sha256": hashlib.sha256(raw).hexdigest(),
            "rule": {**published["rule"], "Lung opacity": extra}}
    path = S.WORK / "phase7_frozen_rule.json"
    if path.exists() and json.loads(path.read_text())["rule"] != note["rule"]:
        raise SystemExit("STOP: another frozen rule exists already")
    if not path.exists():
        path.write_text(json.dumps(note, indent=1))
    print(path.read_text(), "\nRESULT: rules frozen")


if __name__ == "__main__":
    main()
