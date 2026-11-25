import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import os
import argparse
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

CACHE_DIR = "models"
FEATURE_CACHE_PATH = os.path.join(CACHE_DIR, "features_cache.npz")

STAT_FEATURE_NAMES: List[str] = [
    "Word Count",
    "Reference Count",
    "Equation Count",
    "Fig/Table Count",
    "Open-Source Link",
]


def load_features(use_mock: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    載入快取的 773 維特徵矩陣，或於筆電端啟用 --mock 產生合成資料進行流程驗證。
    回傳:
      X: shape (n_samples, 773)
      y: shape (n_samples,)
    """
    if use_mock:
        print("🧪 [Mock 模式] 產生 200 筆合成 773 維特徵資料，僅供筆電端驗證腳本無誤...")
        rng = np.random.default_rng(42)
        n_samples = 200
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int64)

        # 模擬 SciBERT 768 維語意向量 (Accept 略微偏移)
        X_sem = rng.normal(0.0, 1.0, size=(n_samples, 768)).astype(np.float32)
        X_sem[y == 1, :10] += 0.45

        # 模擬 5 維人工統計特徵 (刻意拉大數值尺度，測試 StandardScaler 效果)
        word_cnt = rng.normal(4500, 800, size=(n_samples, 1)) + y[:, None] * 600
        ref_cnt = rng.normal(25, 8, size=(n_samples, 1)) + y[:, None] * 6
        eq_cnt = rng.normal(8, 4, size=(n_samples, 1)) + y[:, None] * 2
        fig_cnt = rng.normal(7, 3, size=(n_samples, 1)) + y[:, None] * 2
        has_link = rng.binomial(1, np.where(y == 1, 0.65, 0.30)).reshape(-1, 1)

        X_stat = np.hstack([word_cnt, ref_cnt, eq_cnt, fig_cnt, has_link]).astype(np.float32)
        X = np.concatenate([X_sem, X_stat], axis=1)  # shape: (n_samples, 773)
        return X, y

    if not os.path.exists(FEATURE_CACHE_PATH):
        raise FileNotFoundError(
            f"❌ 找不到特徵快取 {FEATURE_CACHE_PATH}！\n"
            f"   • 在實驗室電腦：請先執行 `python evaluate_quant.py` 產生快取。\n"
            f"   • 在筆電端測試：請改執行 `python ablation_study.py --mock`。"
        )

    cached = np.load(FEATURE_CACHE_PATH)
    X, y = cached["X"], cached["y"]
    assert X.ndim == 2 and X.shape[1] == 773, f"預期特徵維度 (N, 773)，實際取得 {X.shape}"
    assert len(X) == len(y), "X 與 y 樣本數不一致"
    print(f"📂 已載入真實特徵快取 {FEATURE_CACHE_PATH} | shape: {X.shape}")
    return X, y


def eval_cv_config(
    X_sub: np.ndarray,
    y: np.ndarray,
    use_scaler: bool = True,
    cv: StratifiedKFold = None,
) -> Dict[str, Tuple[float, float]]:
    """使用 5-Fold Stratified CV 評估單一特徵/前處理配置，回傳各項指標之 (mean, std)"""
    if use_scaler:
        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", probability=True, random_state=42),
        )
    else:
        clf = SVC(kernel="rbf", probability=True, random_state=42)

    scores = cross_validate(
        clf,
        X_sub,
        y,
        cv=cv,
        scoring=["accuracy", "f1_macro", "roc_auc"],
        n_jobs=-1,
    )
    return {
        "acc": (scores["test_accuracy"].mean() * 100, scores["test_accuracy"].std() * 100),
        "f1": (scores["test_f1_macro"].mean() * 100, scores["test_f1_macro"].std() * 100),
        "auc": (scores["test_roc_auc"].mean(), scores["test_roc_auc"].std()),
    }


def run_feature_ablation(X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> None:
    """實驗 1：特徵通道消融與 5 維人工特徵逐一移除分析 (LOFO)"""
    configs: List[Tuple[str, np.ndarray]] = [
        ("Statistical Only (5-d)", X[:, 768:]),              # shape: (N, 5)
        ("SciBERT Semantic Only (768-d)", X[:, :768]),       # shape: (N, 768)
        ("Hybrid Full (768 + 5 = 773-d)", X),                # shape: (N, 773)
    ]

    # 加入 Leave-One-Feature-Out (LOFO)：從 773 維中逐一移除單一人工特徵 -> shape: (N, 772)
    for idx, feat_name in enumerate(STAT_FEATURE_NAMES):
        col_to_drop = 768 + idx
        X_lofo = np.delete(X, col_to_drop, axis=1)
        assert X_lofo.shape == (X.shape[0], 772)
        configs.append((f"Hybrid w/o {feat_name} (772-d)", X_lofo))

    print("\n### 實驗 1：特徵通道消融與人工特徵貢獻度 (5-Fold CV)\n")
    print("| 特徵配置 | 維度 | Accuracy (%) | Macro-F1 (%) | ROC-AUC |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for name, X_sub in configs:
        res = eval_cv_config(X_sub, y, use_scaler=True, cv=cv)
        print(
            f"| {name} | {X_sub.shape[1]} | "
            f"{res['acc'][0]:.2f} ± {res['acc'][1]:.2f} | "
            f"{res['f1'][0]:.2f} ± {res['f1'][1]:.2f} | "
            f"{res['auc'][0]:.4f} ± {res['auc'][1]:.4f} |"
        )


def run_scaling_ablation(X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> None:
    """實驗 2：尺度對齊 (StandardScaler) 消融"""
    print("\n### 實驗 2：特徵尺度標準化消融 (773-d Hybrid, 5-Fold CV)\n")
    print("| 前處理配置 | Accuracy (%) | Macro-F1 (%) | ROC-AUC |")
    print("| :--- | :---: | :---: | :---: |")
    for label, use_scaler in [
        ("w/o StandardScaler (原始尺度直接拼接)", False),
        ("w/ StandardScaler (尺度對齊，本系統設定)", True),
    ]:
        res = eval_cv_config(X, y, use_scaler=use_scaler, cv=cv)
        print(
            f"| {label} | "
            f"{res['acc'][0]:.2f} ± {res['acc'][1]:.2f} | "
            f"{res['f1'][0]:.2f} ± {res['f1'][1]:.2f} | "
            f"{res['auc'][0]:.4f} ± {res['auc'][1]:.4f} |"
        )


def run_gate_ablation(X: np.ndarray, y: np.ndarray, cv: StratifiedKFold) -> None:
    """實驗 3：級聯雙閘門閾值敏感度與 LLM 呼叫節省率消融 (Out-of-Fold)"""
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", probability=True, random_state=42),
    )
    # 取得每筆樣本在驗證折上的無洩漏機率預測 -> shape: (N,)
    oof_probs = cross_val_predict(clf, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    total = len(y)

    thresholds = [
        (0.10, 0.90, "嚴格閘門 (10%–90%)"),
        (0.20, 0.80, "預設閘門 (20%–80%，本系統設定)"),
        (0.30, 0.70, "積極省成本 (30%–70%)"),
    ]

    print("\n### 實驗 3：級聯雙閘門閾值消融 (5-Fold Out-of-Fold)\n")
    print("| 閘門設定 | 直接錄取 (%) | 直接退稿 (%) | LLM 節省率 (%) | 需送 LLM (%) | 免 LLM 直判準確率 (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for low, high, desc in thresholds:
        accept_mask = oof_probs > high
        reject_mask = oof_probs < low
        extreme_mask = accept_mask | reject_mask

        n_acc = int(np.sum(accept_mask))
        n_rej = int(np.sum(reject_mask))
        n_ext = int(np.sum(extreme_mask))
        n_llm = total - n_ext

        if n_ext > 0:
            ext_pred = (oof_probs[extreme_mask] >= 0.5).astype(int)
            ext_acc_str = f"{accuracy_score(y[extreme_mask], ext_pred) * 100:.2f}%"
        else:
            ext_acc_str = "N/A"

        print(
            f"| {desc} | {n_acc / total * 100:.2f}% | {n_rej / total * 100:.2f}% | "
            f"**{n_ext / total * 100:.2f}%** | {n_llm / total * 100:.2f}% | {ext_acc_str} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoPeer 消融實驗腳本")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="使用合成假資料測試腳本流程（筆電端無資料集時專用）",
    )
    args = parser.parse_args()

    X, y = load_features(use_mock=args.mock)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    run_feature_ablation(X, y, cv)
    run_scaling_ablation(X, y, cv)
    run_gate_ablation(X, y, cv)
    print("\n✅ 所有消融實驗完成！可直接複製上方 Markdown 表格至簡報或論文。")


if __name__ == "__main__":
    main()