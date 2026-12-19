# supplement/：依審查意見補做的實驗

`analysis.ipynb` 是第一輪分析，沒有重跑（SVM 全量版單獨就要訓練約 12 分鐘）。這個資料夾裡的腳本補做審查意見要求的實驗，
結果合併成 `outputs/results_supplement.json`。口頭報告的 HTML 報告與簡報不在這個 repository 裡；產生它們的程式同時讀取
`results.json`（第一輪）與 `results_supplement.json`（修正），報告與簡報裡的每個數字都來自這兩個檔案。

## 執行順序

在 `ECG-ML/` 下用 venv 的 Python 執行（`jupyter`、`python` 在 PATH 上是 Anaconda 的，會跑錯環境）。

```
.venv/Scripts/python.exe supplement/s1_selection.py              # 只用 validation：LR、決策樹、SVM 子集的設定比較；RF 的 min_samples_leaf 與 5 個種子
.venv/Scripts/python.exe supplement/s2_svm_decomposition.py --config default   # 只用 validation：SVM 的資料量與類別比例分開比較（notebook 設定）
.venv/Scripts/python.exe supplement/s2_svm_decomposition.py --config tuned     # 同上，驗證集選出的設定
.venv/Scripts/python.exe supplement/s3_cnn_ablation.py --seed 42 # 只用 validation、GPU：CNN 對照實驗；種子 42、43、44、45、46 各跑一次
.venv/Scripts/python.exe supplement/s7_importance_audit.py       # 只用 validation：分段 permutation importance、分段重訓；重複列檢查
.venv/Scripts/python.exe supplement/s4_final_retest.py --idle    # 測試集：最終模型（機器空閒時執行，時間才能比較）
.venv/Scripts/python.exe supplement/s5_svm_full_tuned.py --idle  # 測試集：SVM 全量版（驗證集選出的設定）
.venv/Scripts/python.exe supplement/s6_bootstrap.py              # 不訓練模型：bootstrap 區間、配對差異、4 類敏感度分析
.venv/Scripts/python.exe supplement/merge.py                     # 合併成 outputs/results_supplement.json
.venv/Scripts/python.exe supplement/s8_figures.py                # 補充圖 S1~S10 與簡報用的 *_slide.png，並更新 figures/fig_aspect.json
.venv/Scripts/python.exe supplement/s9_annotate_notebook.py      # 在 analysis.ipynb 的 markdown 加上「修正說明」，不執行任何程式
```

`figures/fig_aspect.json` 記錄每張圖的寬高比，供 repository 外的簡報產生程式排版使用。

## 各腳本對應的審查意見

| 腳本 | 審查意見 | 用到的資料 | 內容 |
|---|---|---|---|
| `s1_selection.py` | 3 | train / validation | LR：C × 類別權重；決策樹：深度 × 類別權重；SVM 子集：C × γ × 類別權重。準則：驗證集 Macro-F1 最高。另外記錄 RF 的 `min_samples_leaf` 探測（審查意見 1 的佐證）與 5 個種子。 |
| `s2_svm_decomposition.py` | 4 | train / validation | 四組：每類上限 3,000 的子集（5 個抽樣種子）、筆數相同但維持原始類別比例的子集（5 個種子）、30,000 筆原比例、全部訓練部分。 |
| `s3_cnn_ablation.py` | 5 | train / validation | 4 種架構（GAP 36k、加寬 GAP 65k、縮窄 Flatten 36k、Flatten 65k）× 3 種權重（無、√balanced、balanced）× 2 種學習率，最多 60 個 epoch、patience 10，另含第一輪的訓練規則作對照；5 個種子。 |
| `s4_final_retest.py`、`s5_svm_full_tuned.py` | 3 | 測試集（第二次使用） | 設定沒變的模型重訓以取得逐拍預測，並核對混淆矩陣與 notebook 完全相同；LR 與兩個 SVM 改用驗證集選出的設定。 |
| `s6_bootstrap.py` | 2、6 | 測試集的預測結果 | 以心拍為單位重抽 2,000 次的 95% 百分位區間、模型兩兩配對差異、去掉 Q 類的 4 類 Macro-F1。第 1 名和其他 8 個模型的比較另外算 Bonferroni 校正後的區間（`ci_simultaneous`）；`top_group` 是未校正時與第 1 名差異區間包含 0 的模型，`top_group_simultaneous` 是校正後的，報告與簡報的「分不出高下」以後者為準。 |
| `s7_importance_audit.py` | 6、1 | train / validation | 把 187 個取樣點分段後做 permutation importance（10 次重複），以及只用／拿掉某一段重新訓練；檢查 train 與 test 有沒有完全相同的列。 |

## 注意事項

- **亂數種子**：單一種子的實驗用 42；多種子實驗用 42、43、44、45、46，寫在 `common.py` 的 `SEEDS`。
- **測試集**：只有 `s4`、`s5`（訓練後預測）與 `s6`（只讀預測結果）會碰到測試集。其餘腳本只讀訓練檔。
- **時間**：`s4`、`s5` 要在沒有其他工作時加上 `--idle` 執行，`results_supplement.json` 的 `meta.timing_idle` 才會是 `true`；
  否則報告會標明時間不能用來比較成本。
- **bootstrap 的單位是心拍**：同一位病人的心拍彼此相關，CSV 又沒有病人編號，所以區間比真實的不確定性窄。
- **圖**：`s8_figures.py` 每張圖畫兩個版本。`figures/S*.png` 給報告用，圖內會標出第一輪與修正後的差別；`figures/S*_slide.png` 給簡報用，
  字比較大、不出現「第一輪／修正」的字樣。S9（隨機森林混淆矩陣）與 S10（第 1 名與各模型的配對差異）只有簡報使用。
  可以只重畫指定的圖，例如 `supplement/s8_figures.py s4 s9`。
- **中間結果**在 `outputs/supplement/`，執行紀錄在 `outputs/supplement/logs/`。
