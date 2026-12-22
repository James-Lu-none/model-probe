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
from experiment import check_data, require_smoke, require_test_lock, run_identity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    a = ap.parse_args()
    run = Path(a.run)
    check_data(run)
    if a.split == "test":
        require_test_lock(run)
    identity = run_identity(run)
    require_smoke(run, identity)
    rows = [json.loads(l) for l in open(run / "programs.jsonl")]
    want = [r for r in rows if r["split"] == a.split and (a.split != "train" or r["variant"] in ("A", "B"))]
    ck = run / "ckpt" / a.split
    missing = [r["program_id"] for r in want if not (ck / f"{r['program_id']}.npz").exists()]
    if missing:
        sys.exit(f"missing {len(missing)} checkpoints, e.g. {missing[:3]}")
    with RunLog(run).step(f"collect_{a.split}", inputs={"identity": identity}):
        hid, ids, recs, metas = [], [], [], []
        for r in want:
            with np.load(ck / f"{r['program_id']}.npz") as z:
                if "identity" not in z or z["identity"].item() != identity:
                    raise ValueError(f"Incompatible checkpoint: {r['program_id']}")
                m = json.loads(z["meta"].item())
                metas.append(dict(program_id=r["program_id"], **m))
                items = json.loads(z["recs"].item())
                if len(items) != (0 if a.split == "train" else 18) or any(item["program_id"] != r["program_id"] for item in items):
                    raise ValueError(f"Incorrect behavior row count or identity: {r['program_id']}")
                recs.extend(items)
                if r["variant"] in ("A", "B"):
                    hidden = z["hidden"]
                    if hidden.ndim != 2 or not np.isfinite(hidden).all():
                        raise ValueError(f"Invalid hidden state: {r['program_id']}")
                    hid.append(hidden)
                    ids.append(r["program_id"])
        (run / "features").mkdir(exist_ok=True)
        np.save(run / "features" / f"hidden_{a.split}.npy", np.stack(hid).astype(np.float32))
        (run / "features" / f"hidden_{a.split}_ids.json").write_text(json.dumps(ids))
        pd.DataFrame(metas).to_csv(run / "features" / f"read_positions_{a.split}.csv", index=False)
        if recs:
            df = pd.DataFrame(recs).assign(run_id=run.name)
            df.to_parquet(run / f"{a.split}_behavior.parquet")
            print(a.split, "behaviour rows", len(df))
        print(a.split, "hidden", np.stack(hid).shape, "read tokens", pd.DataFrame(metas).read_token.value_counts().to_dict())


if __name__ == "__main__":
    main()
