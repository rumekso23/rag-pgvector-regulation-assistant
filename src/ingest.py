import hashlib
from pathlib import Path
import pymupdf4llm
from google.genai import types
from src.config import ai_client, EMBEDDING_MODEL, get_db_connection

RAW_PDF_DIR = Path("data/raw_pdfs")


# ==============================================================================
# FUNCTION: compute_sha256(file_path)
# Tujuan: Menghitung sidik jari unik (hash 64 karakter) dari isi biner file PDF.
#         Digunakan untuk mengecek apakah file yang sama sudah pernah masuk DB.
# Dipanggil oleh:
#   - src/ingest.py -> di dalam fungsi ingest_pdf() (baris 46)
# ==============================================================================
def compute_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


# ==============================================================================
# FUNCTION: generate_embedding(text)
# Tujuan: Mengirim teks satu halaman ke Gemini API dan menerima balik daftar
#         768 angka koordinat (vektor) dengan tipe tugas RETRIEVAL_DOCUMENT.
# Dipanggil oleh:
#   - src/ingest.py -> di dalam loop halaman pada fungsi ingest_pdf() (baris 95)
# ==============================================================================
def generate_embedding(text: str) -> list[float]:
    response = ai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768,
        ),
    )
    return response.embeddings[0].values


# ==============================================================================
# FUNCTION: ingest_pdf(file_path, doc_type, entity_code, fiscal_year, authority_level)
# Tujuan: Mengatur seluruh alur ETL untuk 1 file PDF:
#         1. Cek duplikat via hash
#         2. Ekstrak teks PDF per halaman menjadi Markdown
#         3. Insert metadata induk ke tabel 'documents'
#         4. Loop tiap halaman -> buat vektor -> insert ke tabel 'document_chunks'
#         5. Commit transaksi (atau rollback otomatis jika terjadi error di tengah jalan)
# Dipanggil oleh:
#   - src/ingest.py -> di dalam loop file pada fungsi run_batch_ingestion() (baris 133)
# ==============================================================================
def ingest_pdf(
    file_path: Path,
    doc_type: str = "REGULASI",
    entity_code: str = "GENERAL",
    fiscal_year: int = 2026,
    authority_level: int = 1,
):
    # [CALL] Memanggil compute_sha256() untuk mendapatkan hash file
    file_hash = compute_sha256(file_path)

    # [CALL] Memanggil get_db_connection() dari config.py untuk buka koneksi DB
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT doc_id FROM documents WHERE file_hash = %s", (file_hash,)
            )
            if cur.fetchone():
                print(f"[SKIP] {file_path.name} sudah ada di database (hash identik).")
                return

            print(f"[PROSES] Mengekstrak {file_path.name} ke Markdown...")
            pages = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
            total_pages = len(pages)

            cur.execute(
                """
                INSERT INTO documents (
                    file_name, file_hash, doc_type, entity_code,
                    fiscal_year, authority_level, total_pages
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING doc_id
                """,
                (
                    file_path.name,
                    file_hash,
                    doc_type,
                    entity_code,
                    fiscal_year,
                    authority_level,
                    total_pages,
                ),
            )
            doc_id = cur.fetchone()[0]

            inserted_chunks = 0
            for idx, page_data in enumerate(pages):
                content = page_data.get("text", "").strip()
                page_num = page_data.get("metadata", {}).get("page", idx + 1)

                if len(content) < 50:
                    continue

                # [CALL] Memanggil generate_embedding() untuk mengubah teks halaman jadi vektor
                embedding_vec = generate_embedding(content)

                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        doc_id, chunk_index, section_title, page_number,
                        content, token_count, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        idx,
                        f"Halaman {page_num}",
                        page_num,
                        content,
                        len(content.split()),
                        embedding_vec,
                    ),
                )
                inserted_chunks += 1

        conn.commit()
        print(
            f"[SUKSES] {file_path.name}: {inserted_chunks} halaman tersimpan ke database."
        )


# ==============================================================================
# FUNCTION: run_batch_ingestion()
# Tujuan: Memindai folder 'data/raw_pdfs' untuk mencari semua file berakhiran .pdf,
#         lalu memprosesnya satu per satu.
# Dipanggil oleh:
#   - src/ingest.py -> blok utama 'if __name__ == "__main__":' saat menjalankan
#                      perintah 'python -m src.ingest' di terminal (baris 146)
# ==============================================================================
def run_batch_ingestion():
    pdf_files = list(RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"Tidak ada file PDF di folder {RAW_PDF_DIR}. Masukkan 1-3 PDF dulu.")
        return

    for pdf_file in pdf_files:
        # [CALL] Memanggil ingest_pdf() untuk setiap file PDF yang ditemukan
        ingest_pdf(
            file_path=pdf_file,
            doc_type="REGULASI",
            entity_code="DOC-01",
            fiscal_year=2026,
            authority_level=1,
        )


# Entry point utama (seperti 'public static void main' di Java)
if __name__ == "__main__":
    run_batch_ingestion()