# Information-flow pilot

使用乾淨的 codex/iflow-policy-pilot 工作目錄與 f627ca4 的環境。兩張 H100 各保留至少 74 GiB，BF16，Python 3.11、PyTorch 2.9.0、Transformers 4.57.6、NumPy 2.3.5。僅使用 configs/models.yaml 已快取的 llama70 及 qwen72，依序跑。所有指令從 repo 根目錄執行。

```bash
set -euo pipefail
export PYTHONPATH=src:tests HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git rev-parse HEAD
test -z "$(git status --porcelain -- src iflow configs tests)"
python -m unittest test_iflow
python -m iflow.cli audit
out="runs/iflow-$(git rev-parse --short HEAD)"
mkdir -p "$out"
for m in llama70 qwen72; do
  if ! test -d "$out/$m"; then
    python -m iflow.cli freeze "$out/$m" --model "$m"
  fi
done
cmp "$out/llama70/programs.jsonl" "$out/qwen72/programs.jsonl"
for m in llama70 qwen72; do
  dir="$out/$m"
  python -m iflow.cli run "$dir"
  (cd "$dir" && sha256sum decision.json SUMMARY.md analysis/* > replay.sha256)
  python -m iflow.cli analyze "$dir"
  (cd "$dir" && sha256sum -c replay.sha256)
  cat "$dir/SUMMARY.md"
  tar -C "$out" -czf "$dir.tar.gz" "$m"
  sha256sum "$dir.tar.gz"
done
```

正常中斷可用原 commit 原環境重下指令。封印或驗證異常時停止、保留目錄及錯誤訊息。M、N 獨立判決，INVALID 不能改作 NO_GO。完成後只回傳兩份壓縮檔、SHA256、判決與來源偏好分析。勿提交資料、變更門檻或手動重抽。

每模型 400 題 M、80 題 N。greedy 2048 tokens，僅未遇 EOS 的題目沿用原 token 續到總計 4096。自然回答為主，每題記錄嚴格與 recovery 解析，能對齊時回算原答案位置。M 的兩個 mapping 共用同一次推理、移除明確結論後的前綴，800 次回讀，分數只供次要分析及 mapping agreement。GO 本身無法排除固定來源偏好或只檢查部分 context。

若工作站另有 f627ca4 已補跑的輸出，可用 `python -m iflow.check_extension /path/to/extension` 在 CPU 唯讀核對樣本順序、涵蓋率與前 512 個 token。無須重新生成歷史實驗。
