import re
from typing import Tuple, List
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import nltk
from sklearn.metrics.pairwise import cosine_similarity


class ScientificPaperExtractor:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')
        self.model = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def _get_scibert_embedding(self, text: str) -> np.ndarray:
        """將單一文本轉換為 768 維的 SciBERT [CLS] 向量，回傳 shape: (1, 768)"""
        if not isinstance(text, str):
            text = str(text)

        if not text.strip():
            return np.zeros((1, 768), dtype=np.float32)

        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # shape: (1, 768)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)

        return embedding

    def _extract_statistical_features(self, raw_text: str, verbose: bool = False) -> np.ndarray:
        """右通道：提取 5 維人工定義統計特徵，回傳 shape: (1, 5)"""
        word_count = len(raw_text.split())

        ref_matches_ieee = re.findall(r'\[\s*\d+\s*\]', raw_text)
        ref_matches_apa = re.findall(r'(?i)et\s*al', raw_text)
        ref_count = len(ref_matches_ieee) + len(ref_matches_apa)

        eq_matches = re.findall(r'(?i)\bEq(?:uation|\.)?[\s\n]*\(?\d+\)?', raw_text)
        eq_count = len(eq_matches)

        fig_table_count = len(re.findall(r'(?i)\b(?:Fig\.|Figure|Table)[\s\n]+\d+', raw_text))

        link_matches = re.findall(r'(?i)github|huggingface|zenodo', raw_text)
        has_github = 1.0 if len(link_matches) > 0 else 0.0

        if verbose:
            print("\n--- 🕵️‍♂️ Regex 抓取除錯報告 ---")
            print(f"文獻 (APA et al): 抓到 {len(ref_matches_apa)} 次 -> 預覽: {ref_matches_apa[:5]}")
            print(f"公式 (Eq.): 抓到 {len(eq_matches)} 次 -> 預覽: {eq_matches[:5]}")
            print(f"開源連結: 抓到 {len(link_matches)} 次 -> 預覽: {link_matches}")
            print("------------------------------\n")

        # shape: (1, 5)
        return np.array([[word_count, ref_count, eq_count, fig_table_count, has_github]], dtype=np.float32)

    def extract_core_content(
        self,
        raw_text: str,
        abstract_text: str,
        top_k: int = 30,
        verbose: bool = False
    ) -> Tuple[str, np.ndarray]:
        """
        雙通道特徵融合主流程
        回傳: (Top-K 精華純文字, shape=(1, 773) 混合特徵向量)
        """
        sentences = nltk.sent_tokenize(raw_text)
        # 修正：建立獨立的 valid_sentences 清單，確保與 embeddings / similarities 索引 100% 對齊
        valid_sentences: List[str] = [s for s in sentences if len(s.split()) >= 5]

        if not valid_sentences:
            return "", np.zeros((1, 773), dtype=np.float32)

        # shape: (1, 768)
        abstract_embedding = self._get_scibert_embedding(abstract_text)

        sentence_embeddings: List[np.ndarray] = []
        similarities: List[float] = []

        for sentence in valid_sentences:
            sent_emb = self._get_scibert_embedding(sentence)  # shape: (1, 768)
            sentence_embeddings.append(sent_emb)
            sim = float(cosine_similarity(sent_emb, abstract_embedding)[0][0])
            similarities.append(sim)

        actual_k = min(top_k, len(similarities))
        top_indices = np.argsort(similarities)[-actual_k:]
        top_indices_sorted = sorted(top_indices)

        # 修正：從 valid_sentences 取值，避免索引錯位
        extracted_sentences = [valid_sentences[i] for i in top_indices_sorted]
        extracted_text = " ".join(extracted_sentences)

        # 左通道 Mean Pooling -> shape: (1, 768)
        top_embeddings = [sentence_embeddings[i] for i in top_indices_sorted]
        semantic_vector = np.mean(top_embeddings, axis=0)

        # 右通道 5 維統計特徵 -> shape: (1, 5)
        statistical_vector = self._extract_statistical_features(raw_text, verbose=verbose)

        # 多源特徵融合 -> shape: (1, 773)
        hybrid_feature_vector = np.concatenate((semantic_vector, statistical_vector), axis=1)
        assert hybrid_feature_vector.shape == (1, 773), f"預期維度 (1, 773)，實際取得 {hybrid_feature_vector.shape}"

        return extracted_text, hybrid_feature_vector