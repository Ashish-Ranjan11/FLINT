"""Train the XGBoost role prior on measured suites and save it with the package."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_masking import load

from flint.prior import RolePrior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", default="out/suites")
    parser.add_argument("--output", default="src/flint/models")
    args = parser.parse_args()
    data = load(args.suites)
    x, y = np.vstack([d["x"] for d in data]), np.concatenate([d["y"] for d in data])
    groups = np.concatenate([[d["name"]] * len(d["y"]) for d in data])
    RolePrior("xgboost").fit(x, y, groups).save(args.output, {
        "suites": len(set(groups)), "victims": len(data), "rows": len(y),
        "polluters": int((y == 1).sum()), "cleaners": int((y == 2).sum()),
        "mechanisms": sorted({d["kind"] for d in data}), "source": "generated suites"})
    size = sum(p.stat().st_size for p in Path(args.output).glob("*.json"))
    print(f"Saved {args.output} ({size / 1024:.0f} KB) from {len(y)} candidate rows")
    print(json.loads((Path(args.output) / "calibration.json").read_text())["trained_on"])


if __name__ == "__main__":
    main()
