# SDC feasibility pilot

使用乾淨的 codex/semantic-dependency-feasibility 指定 commit、單張空閒 H100 80GB、Python 3.11 或 3.12、NumPy 2.3.5、pandas、SciPy、PyYAML、原 PyTorch CUDA BF16、Transformers 和 Accelerate 環境。只使用本機已快取的 Qwen/Qwen2.5-Coder-32B-Instruct，revision 381fc969f78efac66bc87ff7ddeadb7e73c218a7。由排程器只暴露一張 GPU。勿修改程式或設定，勿收 hidden states、跑 probe 或干預。

在 repo 根目錄使用全新的 OUT。freeze 使用本機 tokenizer 凍結全部題目、規則與版本。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT="$PWD/runs/sdc-$(git rev-parse --short HEAD)"
test ! -e "$OUT"
test -z "$(git status --porcelain -- src configs tests)"
git rev-parse HEAD
PYTHONPATH=tests python -m unittest -v test_sdc
python src/sdc_pilot.py audit
python src/sdc_pilot.py freeze "$OUT"
python src/sdc_pilot.py run "$OUT"
```

先跑 A0 2,880 筆及 A 1,840 筆。只有 A 通過才自動執行 B 4,864 筆。上限 9,584 筆。A0 參與最終正向判決。任何科學判決都停止並打包。正常中斷可在同一環境與 OUT 重下 run 補缺。INVALID 時保留現場並回報，勿刪檔或改門檻。

離線重算、核對並回傳完整壓縮檔與 SHA256。勿提交資料或結果。

```bash
(cd "$OUT" && sha256sum decision.json SUMMARY.md analysis/*/* > before-replay.sha256)
python src/sdc_pilot.py analyze "$OUT"
(cd "$OUT" && sha256sum -c before-replay.sha256)
cat "$OUT/SUMMARY.md"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
```
