# LSF Levels 1｜工作站執行

分支 `codex/lsf-levels-1`。程式會自行生成 D0–D4 題組。沿用原版 7B CUDA BF16 pilot 的設定與工作站環境，兩個模型都重新收集。保留舊 run。

## 1. CPU 驗收

在專案根目錄執行。PARENT 指向含 config.yaml 的原始 pilot 目錄，OUT 指向全新輸出目錄。

```bash
set -euo pipefail
test -f "$PARENT/config.yaml"
test ! -e "$OUT"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q -rs tests
python src/lsf_levels.py --output "$OUT/check"
python - "$OUT/check" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
audit = json.loads((root / "audit.json").read_text())
data = (root / "inputs.jsonl").read_bytes()
assert hashlib.sha256(data).hexdigest() == audit["sha256"] == "1542673183779703a8cf48bf9273bbcf3a0d7ceda67f16a894f54c0981ad054f"
assert audit["counts"] == {"F": 3072, "easy": 102, "S": 96, "L": 96}
assert audit["sources"] == 1680 and not audit["diagnostic_flags"]
print("CPU checks passed")
PY
```

確認新增的 7 項測試都通過。若驗收失敗，先回報原因。

## 2. 每個模型各執行一次

依次設定 MODEL 為 `qwen32`（單卡）和 `qwen72`（僅兩張可見 GPU，每卡至少 74 GiB 可用）。以下命令在同一環境執行。

```bash
RUN="$OUT/$MODEL"
python src/lsf_levels_run.py collect --model "$MODEL" --parent "$PARENT" --output "$RUN"
cmp "$OUT/check/inputs.jsonl" "$RUN/inputs.jsonl"
python src/lsf_levels_run.py probe --run "$RUN"
```

每模型核對 raw 12,876 筆、paired 6,438 筆、hidden 首維 1,536、probe predictions 1,536 筆。easy、L、S 只作校準。正式 F 題組分開問 QF、QN。probe 的 within 留出外層運算，split 留出模板家族。比較相同測試題時使用 common，另列 full。只用 dev 選層與 C。

## 3. 回傳結果

回傳 check 與兩個模型的輸出，包含 behavior.csv、probes/probe_scores.csv、逐筆預測、collection.json、commit、執行命令、測試及異常紀錄。hidden.npy 留在工作站，保留雜湊。按題組整理行為及兩種 probe 的表現，暫不做 activation patching。
