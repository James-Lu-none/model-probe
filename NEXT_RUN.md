# 本輪增量｜區分變數出現、結構路徑與功能影響

五個模型的原始直接問答已完成。本輪只跑 Qwen 32B Coder、72B Instruct，沿用 T1–T8。舊 ZIP 重算 A/B margin，不重跑舊問答。不開 T9/T10，不做 activation patching。

## 1. 新增對照

以下以 x 為查詢目標，三位數依序是 L（函式本體提及）、S（有回傳路徑）、F（影響輸出）。

```python
a = y
b = x if x == y else y
c = x if x != y else y
# 100 回傳 a ^ z，110 回傳 b ^ z，111 回傳 c ^ z
# 000 將 b、c 右邊所有 x 換成 0，回傳 a ^ z
```

每次只問一題。新增 QL、無私密詞彙的全稱 QINV、私密輸入可能改變輸出的 QLEAK，搭配 QS、QF、QN 和雙映射。QINV、QN 的 margin 反向後再比較。只有標籤改變的邊能解讀為方向正確，其餘衡量漂移。

## 2. 工作站執行

切到 `codex/dependence-controls`。原 GPU 環境設定 PARENT＝原始已鎖定的 7B BF16 pilot 目錄，ZIP＝direct-results.zip 路徑，OUT＝新輸出根目錄。先跑測試，確認 tiny Qwen 測試有執行。32B 單卡，72B 限兩張可見 GPU，每卡至少 74 GiB 可用。每模型各執行一次下列命令。

```bash
set -euo pipefail
: "${PARENT:?}" "${ZIP:?}" "${OUT:?}"
python -m pytest -q tests
MODEL=qwen32  # 第二次改 qwen72
python src/lsf_run.py collect --model "$MODEL" --parent "$PARENT" --direct-zip "$ZIP" --output "$OUT/$MODEL"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/lsf_run.py probe --run "$OUT/$MODEL"
```

## 3. 驗收與打包

- 每模型 576 組四聯對照，dev/test 合計 raw 13,824 筆、paired 6,912 筆。檢查 balanced、by_state、wording、original 與 controls 的 margin 明細和分家族摘要。
- hidden 首維應為 2,880（原 A/B 576 加新程式 2,304）。核對 layers.json、readouts.json。probe 分原始 F、000/100、100/110、110/111 四項，僅用 dev 選層。T7/T8 已看過，按探索結果呈現。
- 將兩個模型目錄、probes/、commit、測試與執行紀錄及失敗清單打包成 `lsf-results.zip`。hidden.npy 留工作站並保留雜湊，不打包權重。
