import json
from pathlib import Path
from typing import List, Dict, Any, Optional


class PeerReadLoader:
    def __init__(self, data_dir: str = "data/") -> None:
        self.data_dir = Path(data_dir)

    @staticmethod
    def _parse_label(rev_data: Dict[str, Any]) -> Optional[int]:
        """從 review JSON 取得真實錄取標籤 (1: Accept, 0: Reject)，無明確標籤回傳 None"""
        accepted = rev_data.get("accepted")
        if isinstance(accepted, bool):
            return 1 if accepted else 0

        decision = rev_data.get("decision") or (rev_data.get("metadata") or {}).get("decision")
        if isinstance(decision, str):
            dec_lower = decision.lower()
            if "accept" in dec_lower:
                return 1
            if "reject" in dec_lower:
                return 0
        return None

    @staticmethod
    def _find_parsed_pdf(rev_path: Path) -> Optional[Path]:
        """依據 reviews/<id>.json 推導對應的 parsed_pdfs/<id>.pdf.json（或 <id>.json）"""
        parsed_dir = rev_path.parent.parent / "parsed_pdfs"
        if not parsed_dir.exists():
            return None

        candidates = [
            parsed_dir / f"{rev_path.stem}.pdf.json",
            parsed_dir / f"{rev_path.stem}.json",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def load_data(self) -> List[Dict[str, Any]]:
        papers: List[Dict[str, Any]] = []
        skipped_no_label = 0
        skipped_no_pdf = 0

        print(f"📂 正在掃描 {self.data_dir} 底下的 reviews/*.json 並配對真實標籤...")
        review_paths = sorted(self.data_dir.rglob("reviews/*.json"))

        if not review_paths:
            print("⚠️ 警告：找不到任何 reviews/*.json 檔案，請確認 PeerRead 解壓縮路徑。")
            return papers

        print(f"✅ 尋獲 {len(review_paths)} 筆審查紀錄，開始配對論文內文...")

        for rev_path in review_paths:
            try:
                with open(rev_path, "r", encoding="utf-8") as f:
                    rev_data = json.load(f)

                label = self._parse_label(rev_data)
                if label is None:
                    skipped_no_label += 1
                    continue

                pdf_path = self._find_parsed_pdf(rev_path)
                if pdf_path is None:
                    skipped_no_pdf += 1
                    continue

                with open(pdf_path, "r", encoding="utf-8") as f:
                    pdf_data = json.load(f)

                metadata = pdf_data.get("metadata") or {}
                title = metadata.get("title") or rev_data.get("title") or ""
                abstract_text = metadata.get("abstractText") or rev_data.get("abstract") or ""
                sections = metadata.get("sections") or []

                body_text = " ".join(
                    sec.get("text", "")
                    for sec in sections
                    if isinstance(sec, dict) and sec.get("text")
                )
                full_text = f"{title}\n{abstract_text}\n{body_text}".strip()

                if len(full_text) < 100:
                    continue

                papers.append({
                    "id": rev_path.stem,
                    "text": full_text,
                    "abstract": abstract_text,
                    "label": label,
                })

            except Exception as e:
                print(f"❌ 讀取 {rev_path.name} 時發生錯誤: {e}")
                continue

        n_accept = sum(p["label"] == 1 for p in papers)
        n_reject = len(papers) - n_accept
        print(
            f"🎉 成功配對 {len(papers)} 篇真實標註論文 "
            f"(Accept: {n_accept} | Reject: {n_reject} | 略過無標籤: {skipped_no_label} | 略過缺內文: {skipped_no_pdf})"
        )
        return papers