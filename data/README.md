# data/

| 檔案 | 內容 |
|---|---|
| `mitbih.npz` | 訓練與測試資料，43 MB。程式讀的就是這個檔案。 |
| `make_npz.py` | 從 Kaggle 的兩個 CSV 檔產生 `mitbih.npz` 的程式。 |

## mitbih.npz

Kaggle 提供的是兩個純文字 CSV 檔（412 MB 和 103 MB），超過 GitHub 單一檔案 100 MB 的上限，所以這裡放的是合併壓縮後的版本。

| 陣列 | 對應的 CSV | 形狀 | 型別 |
|---|---|---|---|
| `train` | `mitbih_train.csv` | 87,554 × 188 | float32 |
| `test` | `mitbih_test.csv` | 21,892 × 188 | float32 |

每一列是一個心拍：前 187 欄是波形（0 到 1），第 188 欄是類別標籤（0–4，依序是 N、S、V、F、Q）。

```python
import numpy as np
z = np.load("data/mitbih.npz")
X_train, y_train = z["train"][:, :187], z["train"][:, 187].astype(int)
```

**數值與 CSV 完全相同。** CSV 裡的每個數值都能用 float32 精確表示，`make_npz.py` 轉檔時會逐一比對，有任何一個不同就不寫檔。分析程式原本也是把 CSV 讀進來後轉成 float32 再使用，所以改讀這個檔案不會改變任何結果。

## 用原始 CSV 重新產生

1. 到 Kaggle 下載「ECG Heartbeat Categorization Dataset」：<https://www.kaggle.com/datasets/shayanfazeli/heartbeat>
2. 把 `mitbih_train.csv` 和 `mitbih_test.csv` 放進這個資料夾（壓縮檔裡另外兩個 `ptbdb_*.csv` 用不到）。
3. 在 repository 根目錄執行：

```
.venv/Scripts/python.exe data/make_npz.py
```

CSV 檔已列在 `.gitignore`，不會被上傳。沒有 `mitbih.npz` 時，notebook 和補充腳本會改讀這個資料夾裡的 CSV。

## 來源與授權

- 原始資料：MIT-BIH Arrhythmia Database（Moody & Mark），PhysioNet，DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305)，以 Open Data Commons Attribution License v1.0 釋出。
- 切成單一心拍、重新取樣到 125 Hz 並補零到 187 點的版本，來自 Kachuee, Fazeli & Sarrafzadeh (2018), "ECG Heartbeat Classification: A Deep Transferable Representation"，由作者發布在 Kaggle。
- 這裡的 `mitbih.npz` 只改了儲存格式，內容沒有更動。
