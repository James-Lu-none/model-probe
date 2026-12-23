# LSF v2｜固定回傳位置，交換右側算式

分支 `codex/lsf-matched-rhs`。同組四支程式固定查詢變數、賦值左側順序及整行 return。100→110、110→111 各交換兩個右側算式。題目、標籤和 T1–T8 切分不變，結果仍屬探索性。

## 1. CPU 驗收

在專案根目錄使用原工作站環境。PARENT 指向原始已鎖定的 7B BF16 pilot，ZIP 指向 `direct-results.zip`，OUT 使用新的空目錄。保留舊 run，勿複製舊 hidden.npy 或 probe。

```bash
set -euo pipefail
: "${PARENT:?}" "${ZIP:?}" "${OUT:?}"
python -m pytest -q -rs tests
python src/lsf_controls.py
```

確認 tiny Qwen 測試有執行。驗收 576 組、2,304 支程式，`joint_keys_balanced=true`，遮掉右側算式的 L/S/F 查表基線在 dev、test 都為 144/288。未通過先停下檢查。

## 2. 重新收集及訓練 probe

32B 單卡，72B 僅兩張可見 GPU、每卡至少 74 GiB 可用。各執行一次，第二次把 MODEL 改成 qwen72。

```bash
MODEL=qwen32
RUN="$OUT/$MODEL"
python src/lsf_run.py collect --model "$MODEL" --parent "$PARENT" --direct-zip "$ZIP" --output "$RUN"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/lsf_run.py probe --run "$RUN"
```

原 A/B 問答沿用 ZIP。每模型核對 `collection.json` 的 design 為 `lsf-matched-rhs-v2`、raw 13,824 筆、paired 6,912 筆、hidden 首維 2,880。只用 dev 選層，保留完整文字和結構基線。

## 3. 交付

將兩個 run 目錄（含 audit、inputs、分數、margin、probes、manifest）、commit、命令、測試和失敗紀錄打包為 `lsf-results-v2.zip`。hidden.npy 留工作站並保留雜湊。暫不開 T9/T10 或做 activation patching。
