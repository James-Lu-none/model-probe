# 本輪增量｜補齊四個模型的直接問答

**先確認**　舊 ZIP 的直接答案來自 7B。檢查工作站是否另有同 revision、同資料的完整結果，只補缺少的模型。保留舊 run，不把真值表推導的 F/N 填進直接問答欄。

## 1. 執行

使用分支 `codex/direct-eval-followup`。在專案根目錄啟用原 GPU 環境，將 `PARENT` 設為已鎖定的原始 7B CUDA BF16 pilot 目錄（含 programs.jsonl、features 與 lock），`OUT` 設為本輪新目錄。先跑測試，失敗就先修該項。

```bash
: "${PARENT:?set pilot path}" "${OUT:?set new output path}"
python -m pytest -q tests
python src/build_followup_holdout.py --output "$OUT/holdout"
python src/direct_followup.py --parent "$PARENT" --output "$OUT/qwen32" --model qwen32
```

照最後一行依次替換兩處 `qwen32` 為 `qwen14`、`devstral24`、`qwen72`。72B 使用兩張可見 GPU，每張預留 74 GiB 可用顯存。先做直接 Q-S、Q-F、Q-N，不跑 probe 或 patching。

## 2. 驗收及交付

- 每模型每 split 應有 5,184 筆原始答案、2,592 筆雙映射合併答案。三題主分析各 288 筆，Q-N 四題全對分母 72 組。核對 model_id、revision 和原始分數。
- 保留各模型完整輸出目錄，包含 `*_behavior*.parquet`、`direct_by_family.csv`、混淆矩陣、bootstrap、候選組、smoke、model_context、manifest。
- 合併各模型 CSV，另附已驗證的 7B 直接結果。按模型、split、family 列出 QS/QF/QN BA、映射一致率、QF/QN 互補率與共同正確率、四題全對率。缺項標 NA。
- 將上述資料、holdout、實際命令、commit、測試紀錄及失敗清單打包為 `direct-results.zip`。不含權重與舊 checkpoint。

## 3. 新模板只做 CPU 驗算

```python
# T9
A = u if (u & v) == (u | v) else v
B = u if (u & v) != (u | v) else v
# T10
A = (u & (1 ^ (u ^ v))) | (v & (u ^ v))
B = (u & (u ^ v)) | (v & (1 ^ (u ^ v)))
```

T9/T10 沿用舊外層，T7–T10 另加 `r & (1 ^ w)` 及反相。驗收 120 組、480 支程式、12 份新增真值表。保存 `holdout/programs.jsonl` 和 `holdout/audit.json`，本輪不對新資料推論。
