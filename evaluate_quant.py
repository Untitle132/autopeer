import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import torch  # 強制優先載入，避免 Windows DLL 報錯

import os
from typing import Tuple
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)

from src.dataset_loader import PeerReadLoader
from src.extractor import ScientificPaperExtractor

CACHE_DIR = "models"
FEATURE_CACHE_PATH = os.path.join(CACHE_DIR, "features_cache.npz")


def load_or_extract_features(force_reextract: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    載入快取的 773 維特徵矩陣，或從 PeerRead 重新抽取並存檔。
    回傳:
      X: shape (n_samples, 773)
      y: shape (n_samples,)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    if not force_reextract and os.path.exists(FEATURE_CACHE_PATH):
        print(f"📂 偵測到特徵快取 {FEATURE_CACHE_PATH}，直接載入...")
        cached = np.load(FEATURE_CACHE_PATH)
        X, y = cached["X"], cached["y"]
        assert X.ndim == 2 and X.shape[1] == 773, f"快取特徵維度異常: {X.shape}"
        assert len(X) == len(y), "X 與 y 樣本數不一致"
        return X, y

    loader = PeerReadLoader()
    papers = loader.load_data()
    if not papers:
        raise RuntimeError("❌ 找不到 PeerRead 資料，請確認 data/ 路徑。")

    extractor = ScientificPaperExtractor()
    X_list, y_list = [], []

    print(f"⏳ 開始抽取 {len(papers)} 篇論文的 773 維混合特徵...")
    for idx, paper in enumerate(papers):
        if (idx + 1) % 20 == 0 or (idx + 1) == len(papers):
            print(f"   ... 已處理 {idx + 1}/{len(papers)} 篇")

        full_text = paper.get("text", "")
        if not isinstance(full_text, str) or len(full_text.strip()) < 50:
            continue

        abstract = paper.get("abstract", "")
        if not isinstance(abstract, str) or not abstract.strip():
            abstract = full_text[:1000]

        try:
            _, hybrid_vec = extractor.extract_core_content(
                raw_text=full_text,
                abstract_text=abstract,
                top_k=30,
                verbose=False,
            )
            X_list.append(hybrid_vec[0])  # shape: (773,)
            y_list.append(int(paper["label"]))
        except Exception as e:
            print(f"⚠️ 第 {idx} 篇抽取失敗，略過: {e}")
            continue

    X = np.array(X_list, dtype=np.float32)  # shape: (n_samples, 773)
    y = np.array(y_list, dtype=np.int64)    # shape: (n_samples,)
    assert len(X) > 0, "有效特徵筆數為 0，無法評估"

    np.savez_compressed(FEATURE_CACHE_PATH, X=X, y=y)
    print(f"💾 已將 {X.shape} 特徵矩陣快取至 {FEATURE_CACHE_PATH}")
    return X, y


def evaluate_cascade_gate(y_true: np.ndarray, y_prob: np.ndarray, low: float = 0.20, high: float = 0.80) -> None:
    """分析級聯雙閘門在測試集上的分流比例與極端區間準確率"""
    fast_accept_mask = y_prob > high
    fast_reject_mask = y_prob < low
    ambiguous_mask = (y_prob >= low) & (y_prob <= high)

    total = len(y_true)
    n_accept = int(np.sum(fast_accept_mask))
    n_reject = int(np.sum(fast_reject_mask))
    n_ambig = int(np.sum(ambiguous_mask))
    skip_rate = (n_accept + n_reject) / total * 100

    print("\n================ 🚦 級聯雙閘門效益統計 ================")
    print(f"• 直接錄取 (P > {high:.2f}): {n_accept} 篇 ({n_accept / total * 100:.2f}%)")
    print(f"• 直接退稿 (P < {low:.2f}): {n_reject} 篇 ({n_reject / total * 100:.2f}%)")
    print(f"• 模糊地帶送 LLM ({low:.2f} ≤ P ≤ {high:.2f}): {n_ambig} 篇 ({n_ambig / total * 100:.2f}%)")
    print(f"➔ LLM 呼叫節省率 (Skip Rate): {skip_rate:.2f}%")

    extreme_mask = fast_accept_mask | fast_reject_mask
    if np.sum(extreme_mask) > 0:
        extreme_pred = (y_prob[extreme_mask] >= 0.5).astype(int)
        extreme_acc = accuracy_score(y_true[extreme_mask], extreme_pred) * 100
        print(f"➔ 免 LLM 直接判定區間準確率: {extreme_acc:.2f}% (共 {int(np.sum(extreme_mask))} 篇)")
    print("=======================================================")


def main() -> None:
    X, y = load_or_extract_features(force_reextract=False)

    # 1. 資料集標籤分佈檢查（協助確認是否類別不平衡或誤用測試假標籤）
    counts = np.bincount(y)
    print(f"\n📊 有效樣本總數: {len(y)} 篇 | Reject (0): {counts[0]} 篇 | Accept (1): {counts[1]} 篇")

    # 2. 80/20 分層切分（與 main_classify.py 保持一致）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 使用 Pipeline 確保 StandardScaler 僅在訓練集 fit，杜絕 Data Leakage
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", probability=True, random_state=42)
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\n================ 📊 Hold-out (80/20) 量化評估報告 ================")
    print(f"➔ Accuracy   : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"➔ Macro-F1   : {f1_score(y_test, y_pred, average='macro') * 100:.2f}%")
    print(f"➔ Weighted-F1: {f1_score(y_test, y_pred, average='weighted') * 100:.2f}%")
    print(f"➔ ROC-AUC    : {roc_auc_score(y_test, y_prob):.4f}")
    print("\nConfusion Matrix (列=真實, 欄=預測 [Reject, Accept]):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Reject (0)", "Accept (1)"]))

    # 3. 級聯雙閘門統計
    evaluate_cascade_gate(y_test, y_prob, low=0.20, high=0.80)

    # 4. 5-Fold 分層交叉驗證（論文表格標準 Mean ± Std）
    print("\n⏳ 正在執行 5-Fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        clf,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "f1_macro", "roc_auc"],
        n_jobs=-1,
    )

    print("\n================ 🧪 5-Fold Cross-Validation 結果 ================")
    print(f"➔ Accuracy : {cv_results['test_accuracy'].mean() * 100:.2f}% ± {cv_results['test_accuracy'].std() * 100:.2f}%")
    print(f"➔ Macro-F1 : {cv_results['test_f1_macro'].mean() * 100:.2f}% ± {cv_results['test_f1_macro'].std() * 100:.2f}%")
    print(f"➔ ROC-AUC  : {cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()