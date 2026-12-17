# Multimodal Document Tampering Detection v2.0

Real-time bank document fraud detection using an **optimized 6-signal CV+OCR fusion pipeline** with parallel execution, batched inference, and a modern React dashboard.

---

## 🚀 What's New in v2.0

### Performance Optimizations (6× faster)
- **Batched patch localization** — 20× speedup (single `model.predict()` call instead of 165 sequential)
- **Batched MC Dropout** — 7.5× speedup (tiled input, single forward pass)
- **Parallel pipeline** — OCR, Grad-CAM, MC Dropout, and patch heatmap run concurrently
- **Cached Grad-CAM model** — Built once in `__init__`, not reconstructed per call
- **In-memory ELA** — `BytesIO` instead of disk I/O (4× faster, thread-safe)
- **Early-exit inference** — Skip expensive stages when model is confident (40-60% latency reduction)

### New Features
- **📄 PDF Support** — Upload and analyze PDF documents (via PyMuPDF)
- **🌐 FastAPI REST Backend** — Production-ready API with OpenAPI docs, CORS, API key auth
- **📊 React/Next.js Dashboard** — Modern analytics dashboard with upload, history, settings
- **📋 Report Generation** — HTML and JSON reports with embedded visualizations
- **🔍 Copy-Move Forgery Detection** — 7th signal for detecting cloned regions
- **🏷️ Document Type Classifier** — Auto-detect paystubs, bank statements, IDs, passports
- **⚖️ A/B Testing Framework** — Test fusion weight profiles and auto-select best performer
- **📈 Model Monitoring** — Track prediction drift, latency degradation, and alerting
- **🧪 Adversarial Robustness Testing** — Test against JPEG compression, noise, blur, etc.
- **🔐 Document Hashing** — SHA-256, pHash, dHash for integrity verification
- **🌐 Multi-Language OCR** — Auto-detect language, support for 17+ languages
- **🔔 Alerting System** — Email (SES), Slack, SMS (Twilio), webhook notifications
- **🗂️ Data Augmentation Pipeline** — Synthetic tampering for training data expansion
- **⚡ Model Optimization Scripts** — TFLite (INT8/FP16), ONNX export, benchmarking

---

## Architecture

```
Document Image / PDF
      │
      ├─► ela.py               → ELA tampering score + heatmap (in-memory)
      ├─► grad_cam.py          → Grad-CAM saliency score + heatmap (cached model)
      ├─► mc_dropout.py        → MC Dropout confidence (batched inference)
      ├─► ocr.py               → OCR semantic conflict + extraction confidence
      ├─► patch_localization.py→ Spatial density / overlap (batched patches)
      ├─► copy_move_detection.py → Copy-move forgery detection (new)
      ├─► document_type_classifier.py → Auto document type (new)
      ├─► pdf_structure.py     → Deterministic PDF structure lane (revisions, objects, dates, fonts, signatures)
      │
      └─► fusion.py            → Weighted risk score → Low / Medium / High
            │
            ├─► fusion_ab_testing.py    → A/B test weight profiles
            ├─► model_monitoring.py     → Track drift and performance
            └─► alerting.py             → Send notifications
```

---

## 🔍 PDF structure lane (deterministic)

`pdf_structure.py` reads a PDF as bytes and reports what the file's own structure says about editing.
No model, no score, no threshold, standard library only.

The pixel signals above answer "does this region look recompressed", which on a born-digital PDF is a
guess. The structure answers "was this file edited after it was issued", which a person can check. It
parses the file itself and never repairs it first, because every common PDF library rebuilds a broken
cross-reference table on open, and that rebuild erases the evidence a hand edit leaves behind.

What it reports, each as a named finding carrying the object number, revision, date and page:

| finding | what it means |
| --- | --- |
| `stale_text_in_file` | text no page draws any more is still stored in a content stream inside the file |
| `content_after_text_revision` | an image, a visible annotation or a font arrived on a page after the text it sits on |
| `font_in_later_revision`, `font_used_once` | a font that only exists in a later revision, or is used for a single run |
| `content_changed_without_date_update`, `mod_date_goes_backwards` | page content rewritten while the recorded modification date stayed put or moved backwards |
| `metadata_date_order`, `metadata_info_vs_xmp`, `metadata_date_future` | the dates disagree with each other or with the XMP packet |
| `duplicate_object_number`, `orphan_object`, `broken_xref_offset` | objects listed twice, objects nothing points at, offsets that land on nothing |
| `page_count_mismatch` | the page tree's `/Count` disagrees with the pages that are reachable |
| `objects_after_signature` | objects written after the byte range a signature covers |
| `encrypted_file` | the file is encrypted, so content checks are blind and a clean result is inconclusive |

```bash
python pdf_structure.py samples/tampered_invoice_amount.pdf   # readable report
python pdf_structure.py samples/clean_invoice.pdf --json      # the same as a dict
python demo_app.py                                            # web page, http://127.0.0.1:8765
```

`demo_app.py` is a one-file demo page with no dependencies beyond Python: upload a PDF or click one of
the samples, and it renders the revision table, the pages and every finding. It does not need
TensorFlow or the model files, so it starts in a second on any machine.

`samples/` holds six small PDFs to try: three clean, and three edited in a controlled way (an amount
re-typed over a redaction, a contract edited after signing, an object number appended twice). Each
one's expected verdict is in `samples/README.md`.

**Measured on 73 generated files** (`tools/make_pdf_ground_truth.py`, `tools/run_pdf_lane_eval.py`):
42 of 42 tampered files caught, 0 of 25 clean files flagged, including the same documents re-written
by qpdf, qpdf --linearize, PyMuPDF and pikepdf. The same edits applied to LibreOffice, matplotlib and
PyMuPDF output were caught 5 of 5 with no clean file flagged. Nine tests: `python -m unittest discover -s tests`.

**What it cannot do.** A document edited and then printed to a new PDF leaves no structural trace. A
scan has no text layer, so there is no stale text and no font evidence. Text in a CID font without a
`/ToUnicode` map is dropped rather than guessed at. Signatures are reported by byte range only; the
CMS blob is not validated. And the lane reports evidence, it does not declare forgery: a second save
is normal, and a person reads the findings next to the content.

Full note, including the three worked examples and the false-alarm classes: [`PDF_STRUCTURE_LANE.md`](PDF_STRUCTURE_LANE.md).

---

## Quick Start

### Streamlit App (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
```

### FastAPI Backend
```bash
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000/docs for Swagger UI
```

### React Dashboard
```bash
cd dashboard
npm install
npm run dev
# Open http://localhost:3000
```

---

## Module Reference

| Module | Purpose |
|--------|---------|
| `app.py` | Streamlit UI with parallel pipeline |
| `api_server.py` | FastAPI REST backend |
| `ela.py` | Error Level Analysis (in-memory, multi-quality) |
| `grad_cam.py` | Grad-CAM explainability (cached model) |
| `mc_dropout.py` | MC Dropout uncertainty (batched) |
| `ocr.py` | OCR text extraction |
| `patch_localization.py` | Patch-level tamper heatmap (batched) |
| `fusion.py` | Weighted signal fusion |
| `report_generator.py` | HTML/JSON report generation |
| `document_hashing.py` | Perceptual and cryptographic hashing |
| `copy_move_detection.py` | Copy-move forgery detection |
| `adversarial_testing.py` | Robustness testing suite |
| `multi_language_ocr.py` | Multi-language OCR with auto-detection |
| `document_type_classifier.py` | Document type classification |
| `fusion_ab_testing.py` | A/B testing for fusion weights |
| `model_monitoring.py` | Prediction drift detection |
| `alerting.py` | Email/Slack/SMS/webhook alerts |
| `data_augmentation.py` | Training data augmentation |
| `model_optimization.py` | TFLite/ONNX conversion scripts |
| `dashboard/` | React/Next.js analytics dashboard |

---

## Configuration

Copy `.env.example` to `.env` and configure:
- API authentication
- Alert channels (email, Slack, SMS, webhook)
- CORS origins for the dashboard
- Alert thresholds

---

## Model Optimization

```bash
# TFLite INT8 (75% smaller, 3-4× faster)
python model_optimization.py --format tflite --output model_optimized/

# TFLite FP16 (50% smaller, 1.5-2× faster)
python model_optimization.py --format tflite_fp16 --output model_optimized/

# ONNX (2-3× faster, cross-platform)
python model_optimization.py --format onnx --output model_optimized/

# Benchmark
python model_optimization.py --format benchmark --model model/1
```

---

## License

MIT-0
