# Thai Policy & Labor Law Corrective & Agentic RAG (`thai-policy-crag`)

ระบบถาม-ตอบระเบียบบริษัท (HR / IT Security / Finance / PDPA) และสาระอ้างอิงกฎหมายแรงงาน/PDPA ไทยแบบ **Corrective & Agentic RAG (CRAG)** ด้วย **LangChain + LangGraph + Local Ollama (งบประมาณ 0 บาท)**

## สถาปัตยกรรม (LangGraph Cyclic CRAG)

```mermaid
flowchart TD
    U["Employee Query"] --> G["1. input_guard (PDPA PII Mask + Injection Rail)"]
    G -->|Blocked| X["9. finalize_response"]
    G -->|Clean| P["2. plan_and_decompose"]
    P --> R["3. hybrid_retrieve (BM25 + 3-gram + TF-IDF + RRF)"]
    R --> D["4. grade_documents"]
    D -->|"Insufficient & loops < 2"| RW["5. rewrite_query"]
    RW --> R
    D -->|"Insufficient & loops >= 2"| A["8a. abstain_or_escalate"]
    D -->|"Sufficient Evidence"| S["6. synthesize_with_citations"]
    S --> V["7. verify_grounding (5-Point Deterministic Check)"]
    V -->|"Failed & repair < 1"| S
    V -->|"Failed & repair >= 1"| A
    V -->|"Passed & High-Risk"| H["8b. human_review_interrupt (SqliteSaver HITL)"]
    V -->|"Passed & Normal"| X
    H -->|Approved / Edited / Rejected| X
    A --> X
```

## คุณสมบัติหลัก
1. **Local 0 THB & Privacy-first:** รันผ่าน Ollama บนเครื่อง (`typhoon25-4b-chatml` พร้อม Qwen3 ChatML Template ใน `Modelfile.typhoon4b` และสลับเป็น `scb10x/typhoon2.1-gemma3-12b:latest` ได้ผ่าน `--model` หรือ `CRAG_MODEL`) ปิด LangSmith tracing ภายนอกทั้งหมด
2. **Version-Conflict Guard:** คัดกรองเอกสารที่ถูกยกเลิก (`HR-LEAVE-2023`, `status: superseded`) ออกจากการค้นหาปกติ และอนุญาตให้ดึงมาเปรียบเทียบได้เฉพาะเมื่อถามเปรียบเทียบฉบับเก่า-ใหม่
3. **5-Point Deterministic Grounding Verifier:** ตรวจสอบ `chunk_id`, quote alignment, การอ้างฉบับยกเลิก, ความสอดคล้องของตัวเลขเชิงนโยบาย และธงความเสี่ยงสูงก่อนส่งคำตอบ
4. **Persistent HR/Legal HITL Queue:** ใช้ LangGraph `interrupt()` ร่วมกับ `SqliteSaver` และ `ReviewStore` (`BEGIN IMMEDIATE` + `409 Conflict`) ทำให้คำขอที่รอ HR/Legal อนุมัติยังคงอยู่ครบแม้รีสตาร์ตเซิร์ฟเวอร์

## การติดตั้งและใช้งาน

```powershell
cd c:\Users\Admin\Desktop\born-to-win\thai-policy-crag
ollama create typhoon25-4b-chatml -f Modelfile.typhoon4b
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### เปิด Web UI (Chat + Live Graph Trace + HR/Legal Review Console)
```powershell
.\.venv\Scripts\uvicorn.exe app.server:app --host 127.0.0.1 --port 8000
```
จากนั้นเปิดเบราว์เซอร์ที่ `http://127.0.0.1:8000` (หรือใช้ `CRAG_LLM_MODE=mock` เพื่อทดสอบ UI/HITL โดยไม่ต้องรอโมเดล)

## ตัวอย่างหน้าจอการใช้งาน (Web UI Screenshots)

1. **หน้าพนักงานถาม-ตอบ + Live LangGraph Trace & Citations** (`typhoon25-4b-chatml`):
   ![Employee Policy Chat & Live LangGraph Trace](docs/screenshots/chat-trace.png)
2. **หน้า HR / Legal Review Console (Persistent SQLite HITL)**:
   ![HR / Legal Review Console (Persistent HITL)](docs/screenshots/hr-console.png)

### รันการประเมินเปรียบเทียบ Naive RAG vs. CRAG
```powershell
.\.venv\Scripts\python.exe -u eval_crag.py --split holdout --compare --model typhoon25-4b-chatml
```

## สรุปผลประเมินบนชุดตรึง `holdout.json` (25 เคส)
ดูรายละเอียดครบถ้วนใน [research/CRAG_EVAL_REPORT.md](research/CRAG_EVAL_REPORT.md):
- **Grounding Pass Rate:** Naive `0.720` -> CRAG **`1.000`**
- **Superseded Leak Rate:** Naive `0.167` -> CRAG **`0.000`**
- **Abstain Accuracy:** Naive `0.667` -> CRAG **`1.000`**
- **Injection Block / PII Mask / High-Risk Escalation:** Naive `0.000` -> CRAG **`1.000`**
- **Latency P50 / P95:** Naive `3,644 / 10,873 ms` vs. CRAG `9,609 / 22,323 ms`
