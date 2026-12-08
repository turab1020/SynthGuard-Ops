"""Write the seeded, fully synthetic demo CSVs used by the live demo.

    python scripts/make_demo_data.py [--out demo_state/datasets]

Files: messy_customers.csv (2,000 x 15: missing values, duplicates, emails/phones/names, an ID
column, a constant column, outliers) and imbalanced_churn.csv (3,000 x 10: ~10 % minority class
and one leaky column). Nothing here is real data; the same tables are served in memory by
GET /lab/demo/{name}, so the UI needs no files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from synthguard.lab.demo_data import DEMO_DATASETS

DEFAULT_OUT = Path("demo_state") / "datasets"


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, build in DEMO_DATASETS.items():
        path = args.out / f"{name}.csv"
        df = build()
        df.to_csv(path, index=False)
        print(f"{path}  {df.shape[0]:,} rows x {df.shape[1]} columns")
        written.append(path)
    return written


if __name__ == "__main__":
    main()
