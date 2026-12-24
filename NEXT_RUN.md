# LSF confirmatory v1.0 工作站執行

使用乾淨的 `codex/lsf-confirmatory-v1` checkout、原 a6eff05 的 CUDA BF16 環境與單張 H100。NumPy 固定 2.3.5。使用本機快取的 Qwen2.5-Coder-32B-Instruct，revision `381fc969f78efac66bc87ff7ddeadb7e73c218a7`。不需要 PARENT。只跑此模型，不收 hidden states、不做 probe。

在 repo 根目錄設定全新 OUT。CPU 測試使用合成分數，正式結果只看 OUT。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT="$PWD/runs/lsf-confirm-$(git rev-parse --short HEAD)"
test ! -e "$OUT"
test -z "$(git status --porcelain -- src)"
python -m unittest discover -s tests -p 'test_lsf_confirm.py' -v
python src/lsf_confirm.py audit
python src/lsf_confirm.py freeze "$OUT"
python src/lsf_confirm.py run "$OUT"
```

核對 512 程式、128 診斷、ET/RT/GC 配對 256/256/128。freeze 只驗 tokenizer 與凍結輸入，未完成時顯示 INVALID。run 先跑 2,048 筆；第一關未通過自動停止，只在通過後追加 1,920 筆診斷與 2,048 筆 Plain QF。不可改門檻或以 Plain 補救。正常中斷以相同環境與 OUT 重下 run，只補缺 ID。驗證失敗或其他 INVALID 停止並回報，不清檔、不改 seed、不重跑已收集 ID。

CPU 重算、核對判決與打包整個 OUT，包含逐題 raw 與 frozen plans。只回傳壓縮檔與 SHA256，不提交結果。

```bash
cp "$OUT/decision.json" "$OUT/before-replay.json"
python src/lsf_confirm.py analyze "$OUT"
cmp "$OUT/before-replay.json" "$OUT/decision.json"
cat "$OUT/SUMMARY.md"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
```
