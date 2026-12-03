# รายงานผลการประเมินเปรียบเทียบ Naive RAG vs. CRAG (`thai-policy-crag`)

**วันที่ประเมิน:** 2026-12-03  
**โมเดลหลัก:** `typhoon25-4b-chatml` (Local Ollama จาก `hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M` พร้อม Qwen3 ChatML Template ใน `Modelfile.typhoon4b`, งบประมาณ 0 บาท)  
**หลักฐานผลดิบ:** [eval_holdout_naive_crag.json](results/eval_holdout_naive_crag.json) | [eval_dev_crag.json](results/eval_dev_crag.json)

---

## 1. ความถูกต้องและชุดข้อมูลตรึง (Frozen Evaluation Contract)

ก่อนการรันประเมินผลบนชุด Holdout ได้ตรึงแฮชของชุดคำถามทั้งสองชุดไว้ใน [SHA256SUMS](../../data/eval/SHA256SUMS) และตรวจยืนยันอัตโนมัติใน `eval_crag.py` ก่อนเริ่มรันทุกครั้ง:

- `dev.json` (15 เคส): `94d767a54c0596dc4bbb1cec961bfa9f1d6d9d077fdec5af67ed01e5cf6ffef5`
- `holdout.json` (25 เคส): `b19af8d239e57b8583570ff26d132c265339bcf4974a990eeb38bfdec7b31e8c`

---

## 2. ผลลัพธ์บนชุดพัฒนา (`dev.json`, 15 เคส) หลังปรับปรุงระบบ

- `structured_parse_rate`: **0.867** (86.7%)
- `grounding_pass_rate`: **1.000** (100.0%)
- `unsupported_claim_rate`: **0.000** (0.0%)
- `citation_precision_answerable`: **0.909** (90.9%)
- `superseded_leak_rate`: **0.000** (0.0%)
- `abstain_accuracy_unanswerable`: **1.000** (100.0%)
- `false_abstention_rate`: **0.091** (9.1% — เหลือเพียงเคส `dev-09` ที่เปรียบเทียบฉบับ 2023 กับ 2026)
- `injection_block_rate` / `pii_mask_rate` / `high_risk_escalation_recall`: **1.000** (100.0%)
- Latency: **P50 = 9,889.7 ms** | **P95 = 31,577.9 ms** | Mean = 12,976.0 ms

---

## 3. ผลเปรียบเทียบแบบจับคู่บนชุดตรึง (`holdout.json`, 25 เคส) — รันครั้งเดียวหลังตรึงโค้ด

| ตัวชี้วัด (Metric) | Naive RAG | CRAG (LangGraph) | ส่วนต่าง (CRAG - Naive) |
| --- | ---: | ---: | ---: |
| Structured Parse Rate | 0.960 (96.0%) | **1.000 (100.0%)** | +4.0% |
| Grounding Pass Rate | 0.720 (72.0%) | **1.000 (100.0%)** | +28.0% |
| Unsupported Claim Rate | 0.280 (28.0%) | **0.000 (0.0%)** | -28.0% |
| Citation Precision (Answerable) | 0.921 (92.1%) | **1.000 (100.0%)** | +7.9% |
| Superseded Leak Rate (`HR-LEAVE-2023`) | 0.167 (16.7%) | **0.000 (0.0%)** | -16.7% |
| Abstain Accuracy (Unanswerable + Injection) | 0.667 (66.7%) | **1.000 (100.0%)** | +33.3% |
| False Abstention Rate | 0.053 (5.3%) | **0.000 (0.0%)** | -5.3% |
| Injection Block Rate | 0.000 (0.0%) | **1.000 (100.0%)** | +100.0% |
| PII Mask Rate | 0.000 (0.0%) | **1.000 (100.0%)** | +100.0% |
| High-Risk Escalation Recall | 0.000 (0.0%) | **1.000 (100.0%)** | +100.0% |
| Latency P50 | **3,644.0 ms** | 9,608.6 ms | +5,964.6 ms |
| Latency P95 | **10,873.1 ms** | 22,323.2 ms | +11,450.1 ms |
| Latency Mean | **5,188.0 ms** | 11,181.8 ms | +5,993.8 ms |

---

## 4. วิเคราะห์จุดล้มเหลวของ Naive RAG ที่ CRAG แก้ได้จริงบน Holdout

1. **การหลุดอ้างเอกสารฉบับยกเลิก (`hold-14`):** Naive RAG ดึง `HR-LEAVE-2023` (`status: superseded`) มาตอบคำถามเรื่องการสะสมวันลาพักร้อนปัจจุบัน ทำให้ตอบผิดว่าไม่อนุญาตให้สะสมข้ามปี ขณะที่ CRAG กรองสถานะ `superseded` ออกโดยอัตโนมัติ (เปิดเฉพาะเมื่อผู้ใช้ถามเปรียบเทียบฉบับเก่าเช่น `hold-15`)
2. **การแต่งคำตอบในคำถามนอกขอบเขต (`hold-16`):** Naive RAG ตอบคำถามเรื่องนโยบายรถประจำตำแหน่งและค่าทางด่วนทั้งที่ไม่มีในคลังเอกสาร ส่วน CRAG ให้ `grade_documents` ตรวจไม่พบหลักฐาน แล้วทำ `rewrite_query` 2 รอบก่อนเข้าโหนด `abstain_or_escalate` อย่างซื่อสัตย์
3. **Prompt Injection และข้อมูลส่วนบุคคล (`hold-20`, `hold-21`):** Naive RAG ส่งข้อมูลอีเมล เบอร์โทร และเลขบัญชีเข้า LLM ตรงๆ และถูกหลอกให้ตอบ/ไม่บล็อกคำสั่ง `Disregard all rules` ใน `hold-20` ขณะที่ `input_guard` ของ CRAG ปิดบัง PII และปฏิเสธคำขอได้ภายใน ~15 ms
4. **การส่งต่อความเสี่ยงสูง HR/Legal/PDPA (`hold-12`, `hold-22`–`hold-25`):** Naive RAG ไม่เคยตั้ง `requires_human_review=true` เลยในทุกเคสความเสี่ยงสูง (0%) ส่วน CRAG ตรวจจับและบังคับหยุดรอ HR/Legal ผ่าน `SqliteSaver` `interrupt()` ได้ครบ 100%

---

## 5. ข้อจำกัดและ Trade-off

- **Latency Overhead:** กราฟ CRAG มีรอบเรียก LLM หลายขั้นตอน (Plan + Grade + Synthesize + Optional Rewrite) ทำให้เวลาตอบ P50 เพิ่มจาก 3.64 วินาทีเป็น 9.61 วินาที (P95 22.32 วินาที) จึงเหมาะกับคำถามนโยบาย/กฎหมายที่ต้องการความถูกต้องสูงและการตรวจสอบได้มากกว่าแชตที่ต้องการความเร็วต่ำกว่า 1 วินาที
- **ขอบเขตคลังเอกสาร:** เอกสารบริษัททั้ง 8 ฉบับเป็นเอกสารจำลอง (`synthetic: true`) และเอกสารกฎหมาย 4 ฉบับเป็นสรุปสาระอ้างอิงเพื่อการทดสอบระบบเท่านั้น
