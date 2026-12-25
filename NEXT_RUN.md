# SDC reasoning feasibility

使用指定 commit 的乾淨工作目錄，沿用 c93a5c2 環境與本機 HF 快取。只暴露一張空閒 H100 80GB，Python 3.11、PyTorch 2.9.0 CUDA 12.8、Transformers 4.57.6、Accelerate、NumPy 2.3.5、pandas、SciPy、PyYAML。只跑 Qwen/Qwen2.5-Coder-32B-Instruct BF16，revision 381fc969f78efac66bc87ff7ddeadb7e73c218a7。

在 repo 根目錄執行。BASE 指向上一輪解壓後含 manifest.json 和 raw/ 的 sdc-c93a5c2 目錄，僅供讀取。若位置不同只調整 BASE。OUT 須為新目錄。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BASE="$PWD/runs/sdc-c93a5c2"
export OUT="$PWD/runs/reason-$(git rev-parse --short HEAD)"
test -f "$BASE/manifest.json"
test ! -e "$OUT"
test -z "$(git status --porcelain -- src configs tests)"
git rev-parse HEAD
PYTHONPATH=tests python -m unittest -v test_sdc_reason test_sdc
python src/sdc_reason.py audit --baseline "$BASE"
python src/sdc_reason.py freeze "$OUT" --baseline "$BASE"
python src/sdc_reason.py run "$OUT"
```

沿用 R0 的 4,720 筆分數。完整跑 A0、A 的直接改寫 P、自由推理 R1、表格推理 R2，以及各自的等長中性控制 N1、N2。合計 7,072 次生成、23,600 筆新增評分。任何科學判決都停在這裡，不跑 B 或其他模型，不收 hidden states、不做 probe 或干預。勿修改程式、門檻或原始資料。

正常中斷使用相同環境與 OUT 重下 run，僅補未完成批次。遇 INVALID 保留檔案並回報。完整結束後在同一環境離線重算、核對並打包。回傳壓縮檔、SHA256、decision.json 與 SUMMARY.md，勿提交資料或結果。

```bash
(cd "$OUT" && sha256sum decision.json SUMMARY.md analysis/* > before-replay.sha256)
python src/sdc_reason.py analyze "$OUT"
(cd "$OUT" && sha256sum -c before-replay.sha256)
cat "$OUT/SUMMARY.md"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
```
