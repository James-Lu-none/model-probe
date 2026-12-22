"""Collect per-program checkpoints into {split}_behavior.parquet and features/hidden_{split}.npy."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from runlog import RunLog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-id", default="run01")
    a = ap.parse_args()
    run = Path(a.run)
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    want = [r for r in rows if r["split"] == a.split and (a.split != "train" or r["variant"] in ("A", "B"))]
    ck = run / "ckpt" / a.split
    missing = [r["program_id"] for r in want if not (ck / f"{r['program_id']}.npz").exists()]
    if missing:
        sys.exit(f"missing {len(missing)} checkpoints, e.g. {missing[:3]}")
    with RunLog(run).step(f"collect_{a.split}"):
        hid, ids, recs, metas = [], [], [], []
        for r in want:
            z = np.load(ck / f"{r['program_id']}.npz")
            m = json.loads(str(z["meta"]))
            metas.append(dict(program_id=r["program_id"], **m))
            recs += json.loads(str(z["recs"]))
            if r["variant"] in ("A", "B"):
                hid.append(z["hidden"])
                ids.append(r["program_id"])
        (run / "features").mkdir(exist_ok=True)
        np.save(run / "features" / f"hidden_{a.split}.npy", np.stack(hid).astype(np.float32))
        (run / "features" / f"hidden_{a.split}_ids.json").write_text(json.dumps(ids))
        pd.DataFrame(metas).to_csv(run / "features" / f"read_positions_{a.split}.csv", index=False)
        if recs:
            df = pd.DataFrame(recs).assign(run_id=a.run_id)
            df.to_parquet(run / f"{a.split}_behavior.parquet")
            print(a.split, "behaviour rows", len(df))
        print(a.split, "hidden", np.stack(hid).shape, "read tokens", pd.DataFrame(metas).read_token.value_counts().to_dict())


if __name__ == "__main__":
    main()
