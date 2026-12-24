# LSF confirmatory v1.0 工作站執行

使用乾淨的 `codex/lsf-confirmatory-v1`、雙 H100（各至少 74 GiB 可用）、原 CUDA BF16 環境、NumPy 2.3.5、Transformers、Accelerate 和 mistral-common。先依 `configs/models.yaml` 備齊七個固定 revision 的本機 HF 快取，含權重、tokenizer、chat template 和 Devstral 的 tekken.json。Llama 需已授權。沿用排程器分配的 GPU 順序。不要收 hidden states、訓練 probe 或修改原 config.yaml。

在 repo 根目錄執行。首次使用全新 OUT，舊單模型結果請留在原 commit 重算。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT="$PWD/runs/lsf-confirm-$(git rev-parse --short HEAD)"
test ! -e "$OUT"
test -z "$(git status --porcelain -- src configs)"
PYTHONPATH=tests python -m unittest -v test_lsf_confirm test_lsf_suite
python src/lsf_confirm.py audit
python src/lsf_confirm.py freeze-all --config configs/lsf_confirm.yaml --out "$OUT"
python src/lsf_confirm.py run-all --config configs/lsf_confirm.yaml --out "$OUT"
```

核對 512 程式、128 診斷、ET/RT/GC 配對 256/256/128。CPU 測試故意模擬缺檔，以最終 OK 為準。freeze-all 僅驗收快取與凍結輸入。任何驗收失敗先排除環境問題。run-all 循序執行，每模型先評 2,048 筆，僅該模型第一關通過才追加診斷 1,920 筆及 Plain 2,048 筆。上限 42,112 筆。只有 qwen32 決定主結論，複驗與 Plain 無法補救。

正常中斷以同一環境及 OUT 重下 run-all，只補缺 ID。單模型可用 `python src/lsf_confirm.py run --model llama70 --out "$OUT"`，之後以 run-all 完成整批。NO_GO 只停止該模型。INVALID 保留檔案並回報，禁止清檔、改門檻或解讀為 NO_GO。PENDING 等待整批比較。

CPU 離線重算及核對判決與比較表，打包完整 OUT。回傳壓縮檔與 SHA256，不提交結果。

```bash
(cd "$OUT" && sha256sum */decision.json comparison/*.csv > before-replay.sha256)
python src/lsf_confirm.py analyze-all --config configs/lsf_confirm.yaml --out "$OUT"
(cd "$OUT" && sha256sum -c before-replay.sha256)
cat "$OUT/comparison/SUMMARY.md"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
```
