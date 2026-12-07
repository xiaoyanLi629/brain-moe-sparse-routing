#!/usr/bin/env python3
"""
Compute the demographics of the N=100 analysis sample for the TST revision.

HOW TO USE
----------
1. Log in to https://db.humanconnectome.org  (you already have an account -- this
   is where the imaging data came from).
2. Open the "WU-Minn HCP Young Adult (1200 Subjects Release)" project page.
3. In the "Quick Downloads" panel, download **Behavioral Data**.
   You will get a file named like:  unrestricted_<user>_<date>.csv
4. Copy it onto the server, e.g.

       (copy the downloaded unrestricted_*.csv into data_meta/)

5. Run:

       python scripts/compute_demographics.py path/to/unrestricted_*.csv

IMPORTANT — WHAT YOU CAN AND CANNOT REPORT
------------------------------------------
The UNRESTRICTED file gives Age as a BAND ("22-25", "26-30", "31-35", "36+"),
not as a number. You therefore CANNOT compute a mean and SD of age from it.

The submitted manuscript reported "age range: 22-35 years, M = 28.4, SD = 3.2".
An exact mean and SD require HCP RESTRICTED data, which needs a separate
Restricted Data Use Agreement. Unless you hold that agreement, those two numbers
should not appear in the revision.

The safe, standard way to report this -- and what most HCP papers do -- is the
band distribution, which this script produces.
"""
import sys
from pathlib import Path

import pandas as pd

# Participant IDs are not distributed with this code. Put the IDs you analyse, one per line, in subjects.txt at the
# repository root (see DATA_USE.md).
SUBJECTS = (Path(__file__).resolve().parents[1] / "subjects.txt").read_text().split()


def main(csv_path):
    df = pd.read_csv(csv_path)
    df["Subject"] = df["Subject"].astype(str)

    sub = df[df["Subject"].isin(SUBJECTS)].copy()

    print(f"Analysis sample : {len(SUBJECTS)} subjects")
    print(f"Matched in CSV  : {len(sub)}")
    missing = set(SUBJECTS) - set(sub["Subject"])
    if missing:
        print(f"NOT FOUND       : {sorted(missing)}")
    print()

    if "Gender" in sub.columns:
        g = sub["Gender"].value_counts()
        f = int(g.get("F", 0))
        m = int(g.get("M", 0))
        print(f"Sex   : {f} female, {m} male")
    else:
        print("Sex   : column 'Gender' not present")

    if "Age" in sub.columns:
        bands = sub["Age"].value_counts().sort_index()
        print("Age   : (bands -- the unrestricted release does not give exact ages)")
        for band, n in bands.items():
            print(f"          {band}: n = {n}")
        print()
        print("  Sentence you can paste into the manuscript:")
        parts = "; ".join(f"{b}, $n = {n}$" for b, n in bands.items())
        print(f'    "Participants were 100 healthy young adults '
              f'(age bands: {parts}; {f} female, {m} male)."')
    else:
        print("Age   : column 'Age' not present")

    print()
    print("If you DO hold HCP Restricted access, the restricted file has an exact")
    print("'Age_in_Yrs' column; only then can a mean and SD be reported.")
    if "Age_in_Yrs" in sub.columns:
        a = sub["Age_in_Yrs"].dropna()
        print(f"  -> Age_in_Yrs found: M = {a.mean():.1f}, SD = {a.std():.1f}, "
              f"range {a.min():.0f}-{a.max():.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(Path(sys.argv[1]))
