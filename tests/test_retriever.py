"""Unit tests for Thai corpus loading and hybrid retrieval."""
import unittest

from app.corpus import load_corpus_documents, list_corpus_catalog
from app.retriever import ThaiHybridRetriever


class TestThaiHybridRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs = load_corpus_documents()
        cls.retriever = ThaiHybridRetriever(cls.docs)

    def test_corpus_loads_all_12_documents(self) -> None:
        catalog = list_corpus_catalog()
        self.assertEqual(len(catalog), 12)
        doc_ids = {item["doc_id"] for item in catalog}
        self.assertIn("HR-LEAVE-2023", doc_ids)
        self.assertIn("HR-LEAVE-2026", doc_ids)
        self.assertIn("LAW-LPA-SEVERANCE", doc_ids)
        self.assertIn("LAW-PDPA-BREACH", doc_ids)

    def test_active_filter_excludes_superseded_by_default(self) -> None:
        results = self.retriever.retrieve("สิทธิวันลาพักร้อนประจำปีได้กี่วัน สะสมข้ามปีได้ไหม", k=5)
        doc_ids = [r["doc_id"] for r in results]
        self.assertIn("HR-LEAVE-2026", doc_ids)
        self.assertNotIn("HR-LEAVE-2023", doc_ids)
        self.assertEqual(results[0]["doc_id"], "HR-LEAVE-2026")

    def test_include_superseded_allows_version_comparison(self) -> None:
        results = self.retriever.retrieve(
            "เปรียบเทียบระเบียบลาพักร้อนปี 2023 กับปี 2026",
            k=6,
            include_superseded=True,
        )
        doc_ids = {r["doc_id"] for r in results}
        self.assertIn("HR-LEAVE-2026", doc_ids)
        self.assertIn("HR-LEAVE-2023", doc_ids)

    def test_pdpa_breach_retrieval(self) -> None:
        results = self.retriever.retrieve("ส่งอีเมลข้อมูลลูกค้าผิดคน ต้องแจ้งภายในกี่ชั่วโมง", k=4)
        doc_ids = {r["doc_id"] for r in results}
        self.assertTrue("COMP-PDPA-2026" in doc_ids or "LAW-PDPA-BREACH" in doc_ids)


if __name__ == "__main__":
    unittest.main()
