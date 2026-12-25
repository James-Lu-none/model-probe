# SDC reasoning recovery

使用乾淨的 codex/sdc-reasoning-recovery 工作目錄與原環境。只暴露一張同型 H100，Qwen2.5-Coder-32B-Instruct BF16、本機 HF 快取、Python 3.11、PyTorch 2.9.0 CUDA 12.8、Transformers 4.57.6、NumPy 2.3.5。沿用原套件版本。勿修改門檻、舊資料或程式，不跑 Stage B、其他模型、probe 或干預。

1. 若 8f82b03 的工作仍在跑，保留原工作目錄及 commit，等它完成。正常中斷用原版的 run 續跑。若已有完整結果，直接進入補算，SOURCE 指向含 manifest.json、decision.json、raw/ 與 P、R1、R2 封印的解壓目錄。
2. **只有從未做過 R1/R2 時**才在本分支執行下方的首次生成段落。勿在新 commit 續跑舊版未完成的資料夾。

在 repo 根目錄設定路徑，按實際位置調整 SOURCE。OUT 必須是新的獨立目錄。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export SOURCE="$PWD/runs/reason-8f82b03"
export OUT="$PWD/runs/recovery-$(git rev-parse --short HEAD)"
git rev-parse HEAD
test -z "$(git status --porcelain -- src configs tests)"
PYTHONPATH=tests python -m unittest -v test_sdc_recover test_sdc_reason test_sdc
```

### 首次生成（有原結果就跳過）

```bash
export BASE="$PWD/runs/sdc-c93a5c2"
export SOURCE="$PWD/runs/reason-$(git rev-parse --short HEAD)"
test ! -e "$SOURCE"
python src/sdc_reason.py audit --baseline "$BASE"
python src/sdc_reason.py freeze "$SOURCE" --baseline "$BASE"
python src/sdc_reason.py run "$SOURCE"
```

多張同型 H100 可改用分片生成，結果與單卡相同（批次組成固定，每個 checkpoint 獨立）。freeze 後每張卡跑一個 shard，全部結束後一定要再跑一次不帶 --shard 的 run：它會補齊缺漏批次、嚴格檢查全部 checkpoint、封存並產生報告。shard 失敗時寫入 shard-K-of-N.error，修正後重下同一個 shard 或直接跑收尾 run。

```bash
N=8
for k in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$k python src/sdc_reason.py run "$SOURCE" --shard $k/$N > "$SOURCE.shard$k.log" 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES=0 python src/sdc_reason.py run "$SOURCE"
```

### 補算與重算

freeze 驗證舊資料、重現嚴格判決並在 parsing/ 產出 CPU 解析報告。run 不生成新文字，只補算可對齊的原答案位置與有變動的回讀和控制分數。正常中斷用相同環境及 OUT 重下 run。INVALID 時保留現場並回報。嚴格判決不變，寬鬆解析僅作敏感度分析。

```bash
test -f "$SOURCE/decision.json"
test ! -e "$OUT"
python src/sdc_recover.py freeze "$OUT" --source "$SOURCE"
python src/sdc_recover.py run "$OUT"
(cd "$OUT" && sha256sum decision.json SUMMARY.md parsing/* analysis/* strict/decision.json strict/analysis/* > before-replay.sha256)
python src/sdc_recover.py analyze "$OUT"
(cd "$OUT" && sha256sum -c before-replay.sha256)
cat "$OUT/SUMMARY.md"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
```

回傳 OUT 壓縮檔、SHA256、decision.json 與 SUMMARY.md。OUT 內含重算所需的原始紀錄。不要提交結果。
