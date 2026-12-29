# RAG Regulation Assistant (`pgvector` + Hybrid Search)

Sistem **Retrieval-Augmented Generation (RAG)** berbasis dokumen regulasi (uji coba: **PP No. 35 Tahun 2021**) yang menggabungkan **Semantic Vector Search** (`pgvector`) dan **Keyword Full-Text Search** (`tsvector`) menggunakan algoritma **Reciprocal Rank Fusion (RRF)** di dalam PostgreSQL.

Proyek ini dirancang dengan fokus pada arsitektur *data pipeline* yang idempoten, efisiensi pencarian di level database, evaluasi kuantitatif (*golden dataset*), serta pencegahan halusinasi LLM melalui mekanisme *grounded generation* dengan sitasi halaman wajib.

---

## Fitur Utama

- **Incremental & Idempotent ETL (`src/ingest.py`):** Menghitung sidik jari biner (**SHA-256 hash**) pada setiap file PDF sebelum diproses untuk mencegah duplikasi data maupun pemborosan kuota API *embedding*.
- **Layout-Aware PDF Parsing:** Menggunakan `pymupdf4llm` untuk mengekstrak teks dan struktur tabel dari dokumen PDF menjadi format Markdown bersih dengan pelacakan nomor halaman asli untuk sitasi.
- **Database-Native Hybrid Search (`src/retriever.py`):** Menjalankan pencarian kemiripan kosinus vektor (`HNSW` index) dan pencarian kata kunci eksak bahasa Indonesia (`GIN` index) secara paralel dalam satu kueri SQL CTE, lalu menggabungkan peringkatnya dengan **Reciprocal Rank Fusion (RRF)**.
- **Grounded Generation & Citation Guardrails:** Membatasi model bahasa (`gemini-3.5-flash-lite`) agar hanya menjawab berdasarkan konteks dokumen yang ditemukan di database dan wajib menyertakan sitasi `[Sumber: nama_file, Hal. X]`.
- **Automated Retrieval Evaluation (`tests/evaluate.py`):** Skrip evaluasi kuantitatif berbasis *golden dataset* untuk mengukur performa akurasi mesin pencari (`Hit Rate @3`, `Hit Rate @5`, dan `MRR`) tanpa biaya token LLM chat.

---

## Hasil Evaluasi (Benchmark)

Pengujian dilakukan menggunakan **10 pertanyaan uji** (`tests/golden_dataset.json` — format `expected_pages` & `expected_section`) terhadap dokumen **PP No. 35 Tahun 2021** (56 halaman).

| Iterasi / Strategi Chunking | Hit Rate @3 | Hit Rate @5 | MRR | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| **Sesi 1.3 — Baseline** (`page-level chunking`) | **8/10 (80.0%)** | **8/10 (80.0%)** | **0.750** | 1 halaman penuh = 1 vektor; 7 soal `HIT @1`, 1 soal `HIT @2`, 2 soal `MISS` (`#6`, `#8`) |
| **Sesi 2.3 — Experiment** (`pasal-level chunking`) | **8/10 (80.0%)** | **8/10 (80.0%)** | **0.750** | Pemotongan per Pasal (Regex ketat + pembersihan *header/footer*); 7 soal `HIT @1`, 1 soal `HIT @2`, 2 soal `MISS` (`#3`, `#6`) |

### Analisis Perbandingan
- **Performa Imbang (80.0% / MRR 0.750):** Kedua strategi menghasilkan akurasi yang setara secara keseluruhan, namun dengan keunggulan yang berbeda:
  - Pada **Sesi 2.3 (`pasal-level`)**, pertanyaan besaran uang pesangon (`#8`, `Pasal 40`) berhasil naik menjadi **`HIT @1`** (di Sesi 1.3 sebelumnya `MISS` karena tersaing halaman *Penjelasan* `56` dan pasal turunan lain).
  - Satu-satunya soal yang bergeser menjadi `MISS` di Sesi 2.3 adalah `#3` (`Pasal 16`), karena pasalnya tergabung lintas halaman sehingga tercatat di `Hal. 13` (peringkat #1) sementara `expected_pages` di dataset menargetkan `[12]`.
- **Tantangan Bersama (`#6` — `Pasal 1` Ketentuan Umum):** Kedua strategi sama-sama `MISS` pada pertanyaan definisi waktu kerja lembur (`Pasal 1`, Hal. 3), karena bobot semantik dan kepadatan katanya kalah spesifik dibanding pasal operasional lembur (`Pasal 26–32`, Hal. 17–20).
- **Rencana Sesi 3 (`src/retriever.py`):** Menambahkan filter/penurunan prioritas untuk bagian **Penjelasan** (`section_title NOT ILIKE 'Penjelasan%'`) agar tidak mencuri slot Top-5, serta melakukan *tuning* bobot **RRF** (*Semantic* vs *Keyword*).

### Kalibrasi Similarity Threshold (Sesi 3.1 — `src/retriever.py`)
Pengukuran *cosine distance* (`<=>`) dilakukan menggunakan `tests/check_threshold.py` terhadap 10 pertanyaan relevan (`tests/golden_dataset.json`) dan 5 pertanyaan jebakan di luar dokumen **PP No. 35 Tahun 2021**:

| Kelompok Pertanyaan Uji | Rentang *Cosine Distance* (`<=>`) | Nilai Batas |
| :--- | :---: | :---: |
| **Kelompok A — Relevan** (PP 35/2021, 10 soal) | `0.1974` – `0.2625` | Terjauh: **`0.2625`** |
| **Kelompok B — Jebakan** (*Out-of-Domain*, 5 soal) | `0.3890` – `0.4318` | Terdekat: **`0.3890`** |

- **Celah Aman (*Gap*):** `0.1265` (tanpa *overlap*).
- **Rekomendasi Threshold:** **`0.33`** (titik tengah matematis `0.3257`, dibulatkan ke atas untuk memberi ruang variasi bahasa sehari-hari).

---

## Arsitektur Sistem

Alur kerja dibagi menjadi dua jalur terpisah antara pemrosesan dokumen (*offline*) dan pemrosesan pertanyaan pengguna (*online*):

### 1. Jalur Offline — Data Ingestion Pipeline
1. **Extract & Deduplicate:** Memindai folder `data/raw_pdfs/`, menghitung SHA-256 hash, dan memvalidasi ke tabel `documents`.
2. **Transform & Chunk:** Mengonversi halaman PDF menjadi Markdown terstruktur (mendukung mode `page-level` maupun `pasal-level`).
3. **Embed & Load:** Mengubah setiap potongan teks menjadi vektor 768 dimensi (`gemini-embedding-001` dengan mode `RETRIEVAL_DOCUMENT`) dan menyimpannya secara atomik ke tabel `document_chunks`.

### 2. Jalur Online — Hybrid Retrieval & Generation
1. **Query Embedding:** Mengubah pertanyaan pengguna menjadi vektor 768 dimensi (`RETRIEVAL_QUERY`).
2. **Hybrid Ranking (SQL RRF):** Mengambil kandidat teratas dari *Vector Search* (`<=>`) dan *Full-Text Search* (`plainto_tsquery('indonesian', ...)`), lalu menghitung skor gabungan RRF langsung di PostgreSQL.
3. **Answer Synthesis:** Menyuntikkan 5 rujukan teratas ke *system prompt* bersuhu rendah (`temperature=0.1`) untuk menghasilkan jawaban terstruktur beserta daftar sumber rujukan.

---

## Tech Stack

| Komponen | Teknologi | Kegunaan |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.11+ | Orkestrasi pipeline ETL, retrieval, dan evaluasi |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector` (Docker) | Penyimpanan relasional, indeks HNSW vektor, dan indeks GIN FTS |
| **PDF Extraction** | `pymupdf4llm` | Ekstraksi dokumen PDF ke Markdown per halaman |
| **Embedding & LLM** | Google GenAI SDK (`gemini-embedding-001`, `gemini-3.5-flash-lite`) | Pembuatan vektor 768 dimensi dan sintesis jawaban |
| **Database Driver** | `psycopg` (v3) + `pgvector` | Koneksi PostgreSQL modern dan serialisasi tipe vektor |

---

## Struktur Proyek

```text
rag-pgvector-regulation-assistant/
├── data/
│   └── raw_pdfs/             # Direktori penyimpanan dokumen PDF sumber
├── sql/
│   └── 01_init_schema.sql    # Skrip DDL tabel documents, document_chunks, serta indeks HNSW & GIN
├── src/
│   ├── __init__.py
│   ├── config.py             # Konfigurasi environment, koneksi DB, dan client Gemini
│   ├── ingest.py             # Pipeline ETL incremental (PDF -> Markdown -> Vector -> DB)
│   └── retriever.py          # Mesin Hybrid Search (RRF) dan antarmuka tanya-jawab CLI
├── tests/
│   ├── evaluate.py           # Skrip evaluasi akurasi retrieval (Hit Rate & MRR)
│   └── golden_dataset.json   # Daftar pertanyaan uji & kunci jawaban (expected_pages & expected_section)
├── .env.example              # Template konfigurasi environment variables
├── .gitignore
└── requirements.txt