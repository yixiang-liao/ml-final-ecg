# ECG 心拍分類：傳統機器學習與 1D-CNN 的比較

高雄醫學大學「機器學習原理」課程期末專題。輸入是一次心跳的波形（187 個取樣點，125 Hz），輸出是 AAMI 五類之一：N（正常）、S（上心室異位）、V（心室異位）、F（融合）、Q（未分類／節律器）。專題在同一份資料上比較九個模型。

## 結果

測試集 21,892 拍。主要指標是 Macro-F1，因為 N 類約佔 83%，準確率會被 N 類拉高。

| 模型 | Test Macro-F1 | 95% 區間 | Accuracy |
|---|---|---|---|
| Random Forest | 0.889 | 0.876–0.902 | 0.977 |
| 1D-CNN (Flatten, unweighted) | 0.879 | 0.863–0.893 | 0.979 |
| KNN (k=3) | 0.877 | 0.862–0.890 | 0.976 |
| SVM-RBF (Full) | 0.865 | 0.850–0.880 | 0.977 |
| Decision Tree | 0.806 | 0.789–0.820 | 0.955 |
| SVM-RBF (Subset) | 0.770 | 0.757–0.783 | 0.926 |
| Logistic Regression | 0.664 | 0.645–0.682 | 0.915 |
| 1D-CNN (GAP, spec) | 0.652 | 0.642–0.662 | 0.856 |
| Nearest Centroid | 0.340 | 0.331–0.349 | 0.539 |

區間是以心拍為單位重抽 2,000 次的 bootstrap 百分位區間。表中數字來自 `outputs/results_supplement.json`。`1D-CNN (GAP, spec)` 是開工前原訂的架構（全域平均池化、加權損失），`1D-CNN (Flatten, unweighted)` 是消融實驗中驗證集分數最高的版本。

讀這張表時要注意三件事：

- **前三名分不出高下。** 隨機森林、Flatten 版 CNN 和 KNN 兩兩配對比較後，差異區間都包含 0（經 Bonferroni 校正）。
- **所有分數都是樂觀的上界。** 這份資料按心拍隨機切分，同一位病人的心拍會同時出現在訓練、驗證和測試集，CSV 裡也沒有病人編號，所以無法評估對新病人的表現。
- **區間比真實的不確定性窄。** 同一位病人的心拍彼此相關，以心拍為單位重抽會低估變異。

## 資料

資料已經放在 repository 裡：`data/mitbih.npz`（43 MB），clone 之後不必另外下載。

Kaggle 原始的兩個 CSV 檔沒有放進來，因為資料集太大：訓練檔 412 MB、測試檔 103 MB，合計超過 500 MB，而 GitHub 會擋下超過 100 MB 的單一檔案，光是訓練檔就放不進來。`mitbih.npz` 是這兩個 CSV 合併壓縮後的版本，數值與 CSV 完全相同，所以用哪一個來源讀，結果都一樣。轉檔方式和檔案格式見 [data/README.md](data/README.md)；想要原始 CSV 的話，可以從下面的 Kaggle 連結下載。

| 陣列 | 對應的 CSV | 筆數 | 用途 |
|---|---|---|---|
| `train` | `mitbih_train.csv` | 87,554 | 訓練；其中分層抽出 15% 作驗證集，用於所有調參 |
| `test` | `mitbih_test.csv` | 21,892 | 只在最終評估使用 |

每一列是一個心拍：前 187 欄是波形，第 188 欄是類別標籤（0–4）。

- 來源：Kaggle「[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)」（Kachuee et al., 2018 的預處理版本）。
- 原始資料：MIT-BIH Arrhythmia Database（Moody & Mark；PhysioNet，DOI 10.13026/C2F305），以 Open Data Commons Attribution License v1.0 釋出。

## 這個 repository 放了什麼

```
ECG-ML/
├── analysis.ipynb     第一輪完整分析（已執行，含輸出）
├── supplement/        依審查意見補做的實驗，說明見 supplement/README.md
├── data/              資料：mitbih.npz（訓練與測試），以及產生它的 make_npz.py
├── figures/           圖：01–21 來自 notebook，S1–S10 來自補充實驗
├── outputs/           結果：results.json（第一輪）、results_supplement.json（修正後）
├── slides/            口頭報告的簡報（PDF）
└── requirements.txt
```

- **程式**：`analysis.ipynb` 和 `supplement/` 裡的腳本，可以重現所有結果。
- **資料**：壓縮後的 `data/mitbih.npz`。原始 CSV 太大，沒有放（見上一節）。
- **結果與圖**：`outputs/` 的 JSON 與 CSV、`figures/` 的 PNG。
- **簡報**：`slides/` 裡的 PDF，是口頭報告時使用的版本，最後幾頁是對老師講評的回應。

沒有放的：兩個原始 CSV 檔、簡報的 PowerPoint 原始檔，以及給組員看的 HTML 報告。

## 安裝

需要 Python 3.12。`requirements.txt` 指定的是 PyTorch 的 CUDA 13.0 版本；沒有 NVIDIA GPU 的話，請把 torch 那一行換成適合自己環境的版本。

```
uv venv --python 3.12
uv pip install -r requirements.txt --index-strategy unsafe-best-match
.venv/Scripts/python.exe -m ipykernel install --sys-prefix --name ecg-ml
```

## 執行

以下指令都在這個資料夾下執行。

重跑第一輪分析（完整執行以 SVM 全量版最久，單獨訓練約 12 分鐘）：

```
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace analysis.ipynb --ExecutePreprocessor.kernel_name=ecg-ml --ExecutePreprocessor.timeout=-1
```

想先快速確認流程能跑，可以設定環境變數 `ECG_FAST=1`，資料會被抽樣、調參範圍也會縮小。這種執行會覆蓋 `figures/` 和 `outputs/`，之後要再完整跑一次。

補充實驗的腳本、執行順序和各自回答的問題，見 [supplement/README.md](supplement/README.md)。

## 方法摘要

- **切分**：訓練檔分層抽 15% 作驗證集，調參和設定比較只看驗證集；最終模型用訓練加驗證重訓後，才在測試集上評分。
- **亂數種子**：單一種子的實驗用 42，多種子實驗用 42–46。
- **硬體**：Windows、32 執行緒 CPU、NVIDIA RTX 5060。KNN 和 1D-CNN 用 GPU，scikit-learn 的模型用 CPU，所以訓練時間只能代表這台機器。
- **測試集用了兩次的模型**：邏輯斯迴歸和兩個 SVM 在第一輪之後改用驗證集選出的設定，重新在測試集上評分。這三個模型的分數因此比其他模型多看過一次測試集。

## 參考文獻

- Kachuee M, Fazeli S, Sarrafzadeh M. ECG Heartbeat Classification: A Deep Transferable Representation. *IEEE ICHI*; 2018.
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol Mag*. 2001;20(3):45–50.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng*. 2004;51(7):1196–1206.
