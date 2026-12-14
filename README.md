# RAG Hybrid Search & Incremental ETL Pipeline (`pgvector`)

Sistem **Retrieval-Augmented Generation (RAG)** berbasis dokumen regulasi yang menggabungkan **Semantic Vector Search** (`pgvector`) dan **Keyword Full-Text Search** (`tsvector`) menggunakan algoritma **Reciprocal Rank Fusion (RRF)** di dalam PostgreSQL.

Proyek ini dirancang dengan fokus pada arsitektur *data pipeline* yang idempoten, efisiensi pencarian di level database, serta pencegahan halusinasi LLM melalui mekanisme *grounded generation* dengan sitasi halaman wajib.

---

## Fitur Utama

* **Incremental & Idempotent ETL (`src/ingest.py`):** Menghitung sidik jari biner (**SHA-256 hash**) pada setiap file PDF sebelum diproses untuk mencegah duplikasi data maupun pemborosan kuota API *embedding*.
* **Layout-Aware PDF Parsing:** Menggunakan `pymupdf4llm` untuk mengekstrak teks dan struktur tabel dari dokumen PDF menjadi format Markdown bersih per halaman dengan pelacakan nomor halaman yang presisi.
* **Database-Native Hybrid Search (`src/retriever.py`):** Menjalankan pencarian kemiripan kosinus vektor (`HNSW` index) dan pencarian kata kunci eksak bahasa Indonesia (`GIN` index) secara paralel dalam satu kueri SQL CTE, lalu menggabungkan peringkatnya dengan **Reciprocal Rank Fusion (RRF)**.
* **Grounded Generation & Citation Guardrails:** Membatasi model bahasa (`gemini-3.5-flash-lite`) agar hanya menjawab berdasarkan konteks dokumen yang ditemukan di database dan wajib menyertakan sitasi `[Sumber: nama_file, Hal. X]`.

---

## Arsitektur Sistem

Alur kerja dibagi menjadi dua jalur terpisah antara pemrosesan dokumen (*offline*) dan pemrosesan pertanyaan pengguna (*online*):

### 1. Jalur Offline — Data Ingestion Pipeline
1. **Extract & Deduplicate:** Memindai folder `data/raw_pdfs/`, menghitung SHA-256 hash, dan memvalidasi ke tabel `documents`.
2. **Transform & Chunk:** Mengonversi halaman PDF menjadi Markdown terstruktur.
3. **Embed & Load:** Mengubah setiap potongan teks menjadi vektor 768 dimensi (`gemini-embedding-001` dengan mode `RETRIEVAL_DOCUMENT`) dan menyimpannya secara atomik ke tabel `document_chunks`.

### 2. Jalur Online — Hybrid Retrieval & Generation
1. **Query Embedding:** Mengubah pertanyaan pengguna menjadi vektor 768 dimensi (`RETRIEVAL_QUERY`).
2. **Hybrid Ranking (SQL RRF):** Mengambil kandidat teratas dari *Vector Search* (`<=>`) dan *Full-Text Search* (`plainto_tsquery('indonesian', ...)`), lalu menghitung skor gabungan RRF langsung di PostgreSQL.
3. **Answer Synthesis:** Menyuntikkan 5 rujukan teratas ke *system prompt* bersuhu rendah (`temperature=0.1`) untuk menghasilkan jawaban terstruktur beserta daftar sumber rujukan.

---

## Tech Stack

| Komponen | Teknologi | Kegunaan |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.11+ | Orkestrasi pipeline ETL dan kueri retrieval |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector` (Docker) | Penyimpanan relasional, indeks HNSW vektor, dan indeks GIN FTS |
| **PDF Extraction** | `pymupdf4llm` | Ekstraksi dokumen PDF ke Markdown per halaman |
| **Embedding & LLM** | Google GenAI SDK (`gemini-embedding-001`, `gemini-3.5-flash-lite`) | Pembuatan vektor 768 dimensi dan sintesis jawaban |
| **Database Driver** | `psycopg` (v3) + `pgvector` | Koneksi PostgreSQL modern dan serialisasi tipe vektor |

---

## Struktur Proyek

```text
rag-pgvector-hybrid-search/
├── data/
│   └── raw_pdfs/          # Direktori penyimpanan dokumen PDF sumber
├── sql/
│   └── 01_init_schema.sql # Skrip DDL tabel documents, document_chunks, serta indeks HNSW & GIN
├── src/
│   ├── __init__.py
│   ├── config.py          # Konfigurasi environment, koneksi DB, dan client Gemini
│   ├── ingest.py          # Pipeline ETL incremental (PDF -> Markdown -> Vector -> DB)
│   └── retriever.py       # Mesin Hybrid Search (RRF) dan antarmuka tanya-jawab CLI
├── .env.example           # Template konfigurasi environment variables
├── .gitignore
└── requirements.txt