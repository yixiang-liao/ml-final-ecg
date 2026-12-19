"""S9 - add "修正說明" notes to the markdown cells of analysis.ipynb. Nothing is executed and no code or output changes.

The notebook is the first-run analysis and is deliberately not re-run (its full-data SVM alone trains for ~12 minutes).
These notes point the reader to the supplement where a statement in the notebook has been superseded or needs a more
careful reading. Idempotent: a cell that already carries the marker is rewritten, not appended to twice.
Numbers in the notes are read from outputs/results.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_results

MARK = "\n\n> **修正說明"
R = load_results()
cw = R["preprocessing"]["class_weights"]
abl = {a["tag"]: a for a in R["cnn"]["ablation"]}
knn = R["tuning"]["knn"]

NOTES = {
    "# ECG 心律不整分類（MIT-BIH）｜分析 Notebook": (
        "（補充實驗）**　本 notebook 是第一輪分析，沒有重跑。依審查意見所做的修正與補充實驗放在 `supplement/`，"
        "結果存於 `outputs/results_supplement.json`；`report.html` 與簡報以修正後的結果為準。主要差異：(1) 邏輯斯迴歸與 SVM 的設定改由驗證集選出後重新測試"
        "（測試集第二次使用，已在報告 10.6 節揭露）；(2) 加入 bootstrap 區間、SVM 對照組、CNN 對照實驗與 permutation importance。"
        "下面各節以「修正說明」標出被取代、或需要保守解讀的地方。"),
    "## §6 Extended Models（5 類）": (
        "**　上表中 Logistic Regression 與兩個 SVM 的設定（`class_weight='balanced'`，SVM 的 C 與 γ 用預設值）當時沒有在驗證集上比較過。"
        "`supplement/s1_selection.py` 補做了這個比較，最終報告採用驗證集選出的設定；本 notebook 後面的 LR、SVM 測試結果屬於第一輪設定。"
        "決策樹的 `class_weight` 也補做了比較，結論是維持原設定。"),
    "### 1D-CNN（PyTorch，GPU）": (
        f"**　(1) 上文的「27 倍」有誤：{cw['F']:.1f} 是 F 類權重本身，N 類權重是 {cw['N']:.3f}，兩者相差約 {cw['F'] / cw['N']:.0f} 倍。"
        f"(2) 這個 2×2 消融把 GAP 換成 Flatten 時，參數量也從 {abl['gap_weighted']['params']:,} 增加到 {abl['flatten_weighted']['params']:,}；"
        "每個設定只跑一個種子，early stopping 的 patience 只有 4，學習率固定，類別權重也只比較了「balanced」與「不加權」。"
        "單憑這四個數字不能判斷差距來自哪個因素。對照實驗（參數量相同的版本、較小的學習率、較長的 patience、√balanced 權重、5 個種子）"
        "見 `supplement/s3_cnn_ablation.py` 與報告 7.7 節。"),
    "## §7 Hyperparameter Tuning（只看 validation）": (
        f"**　這裡選出的設定都落在「最能記住訓練資料」的一端：KNN 選 k = {knn['best_k']}（k = 1 與 k = 3 的驗證分數幾乎相同），"
        "決策樹與隨機森林都選不限深度。驗證集是從同一批心拍隨機切出來的，同一位病人的心拍會同時出現在訓練與驗證兩邊，"
        "這種切法本來就偏好記憶型設定，不能解讀成「對新病人最好的設定」。詳見報告第 12 節。"),
    "## §9 Final Evaluation on Test Set": (
        "**　「唯一一次」只對本 notebook 成立。修正時，邏輯斯迴歸與兩個 SVM 改用驗證集選出的設定，在測試集上重新評估了一次"
        "（`supplement/s4_final_retest.py`、`supplement/s5_svm_full_tuned.py`）；其餘模型設定不變，只是重新訓練以取得逐拍預測，供 bootstrap 使用。"
        "新舊結果並列於報告 10.6 節。"),
    "## §10 Summary & Limitations": (
        "**　限制 1 需要補充：驗證集同樣是心拍層級切分，所以調參本身也受影響；本專題所有分數應讀作「隨機心拍切分下的結果，是病人間泛化能力的樂觀上界」。"
        "完整的限制清單（模型排名的不確定性、測試集重複使用、Q 類含節律器心拍、時間比較限於本機硬體、impurity 重要度的偏誤）見報告第 12 節。"
        "下方程式自動產生的文字結論屬於第一輪結果。"),
}


def main():
    path = ROOT / "analysis.ipynb"
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    done = set()
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        src = "".join(c["source"])
        for head, note in NOTES.items():
            if src.startswith(head):
                base = src.split(MARK)[0].rstrip()
                new = base + MARK + note
                c["source"] = new.splitlines(keepends=True)
                done.add(head)
    missing = set(NOTES) - done
    assert not missing, f"cells not found: {missing}"
    indent = 1 if raw.startswith('{\n "') else 2
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
    print(f"annotated {len(done)} markdown cells in {path.name}; code cells and outputs untouched")


if __name__ == "__main__":
    main()
