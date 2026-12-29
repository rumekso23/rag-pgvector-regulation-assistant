import hashlib
import re
from pathlib import Path
import pymupdf4llm
from google.genai import types
from src.config import ai_client, EMBEDDING_MODEL, get_db_connection

RAW_PDF_DIR = Path("data/raw_pdfs")


# ==============================================================================
# FUNCTION: compute_sha256(file_path)
# Tujuan: Menghitung sidik jari unik (hash SHA-256 sepanjang 64 karakter) dari
#         isi biner file PDF untuk mendeteksi duplikasi file sebelum diproses.
# Dipanggil oleh:
#   - src/ingest.py -> di dalam fungsi ingest_pdf()
# ==============================================================================
def compute_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


# ==============================================================================
# FUNCTION: generate_embedding(text)
# Tujuan: Mengirim teks satu Pasal ke Gemini API dan menerima balik daftar
#         768 angka koordinat (vektor) dengan tipe tugas RETRIEVAL_DOCUMENT.
# Dipanggil oleh:
#   - src/ingest.py -> di dalam loop pasal pada fungsi ingest_pdf()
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
# FUNCTION: split_by_pasal(pages)
# Tujuan: Menggabungkan halaman PDF dengan penanda [[PAGE_X]], membersihkan
#         header/footer berulang, lalu memecah teks HANYA pada judul Pasal yang
#         berdiri sendiri (bukan rujukan seperti "Pasal 40 ayat (2);").
#         Bagian Penjelasan di akhir dokumen diberi label "Penjelasan Pasal X".
# Dipanggil oleh:
#   - src/ingest.py -> di dalam fungsi ingest_pdf() sebelum proses embedding
# ==============================================================================
def split_by_pasal(pages: list[dict]) -> list[dict]:
    full_text_parts = []
    for idx, page_data in enumerate(pages):
        page_num = page_data.get("metadata", {}).get("page", idx + 1)
        text = page_data.get("text", "").strip()
        # Bersihkan header/footer berulang khas dokumen peraturan Indonesia
        text = re.sub(
            r"PRES[Ii]DEN\s+REPUBLIK\s+INDONESIA", "", text, flags=re.IGNORECASE
        )
        text = re.sub(r"^\s*#{0,6}\s*-?\s*\d+\s*-?\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"-{3,}", "", text)
        full_text_parts.append(f"\n[[PAGE_{page_num}]]\n{text}")

    combined_text = "\n".join(full_text_parts)

    # Regex KETAT: hanya potong jika baris diawali "Pasal <angka>" dan BUKAN diikuti "ayat"/tanda baca rujukan
    pasal_pattern = re.compile(
        r"(?=\n\s*(?:\*{1,2}|#{1,6})?\s*Pasal\s+\d+\s*(?:\*{1,2})?\s*(?:\n|$))",
        re.IGNORECASE,
    )
    raw_chunks = pasal_pattern.split(combined_text)

    structured_chunks = []
    current_page = 1
    in_penjelasan = False

    for raw in raw_chunks:
        page_markers = re.findall(r"\[\[PAGE_(\d+)\]\]", raw)
        chunk_start_page = int(page_markers[0]) if page_markers else current_page
        if page_markers:
            current_page = int(page_markers[-1])

        clean_text = re.sub(r"\[\[PAGE_\d+\]\]", "", raw).strip()
        if len(clean_text) < 50:
            continue

        # Deteksi jika sudah masuk bagian PENJELASAN di akhir PP 35/2021
        if re.search(
            r"PENJELASAN\s+ATAS\s+PERATURAN|I\.\s*UMUM|II\.\s*PASAL\s+DEMI\s+PASAL",
            clean_text,
            re.IGNORECASE,
        ):
            in_penjelasan = True

        title_match = re.search(
            r"^(?:\*{1,2}|#{1,6})?\s*(Pasal\s+\d+)", clean_text, re.IGNORECASE
        )
        if title_match:
            base_title = title_match.group(1).title()
            section_title = f"Penjelasan {base_title}" if in_penjelasan else base_title
        else:
            section_title = f"Pembukaan / Bagian Awal (Hal. {chunk_start_page})"

        structured_chunks.append(
            {
                "section_title": section_title,
                "page_number": chunk_start_page,
                "content": clean_text,
            }
        )

    return structured_chunks


# ==============================================================================
# FUNCTION: ingest_pdf(file_path, doc_type, entity_code, fiscal_year, authority_level)
# Tujuan: Mengatur seluruh alur ETL untuk 1 file PDF:
#         1. Cek duplikat via hash SHA-256
#         2. Ekstrak PDF ke Markdown per halaman
#         3. Pecah hasil ekstraksi menjadi potongan per Pasal via split_by_pasal()
#         4. Insert metadata induk ke tabel 'documents'
#         5. Loop tiap Pasal -> buat vektor -> insert ke tabel 'document_chunks'
#         6. Commit transaksi ke PostgreSQL
# Dipanggil oleh:
#   - src/ingest.py -> di dalam loop file pada fungsi run_batch_ingestion()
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

            # [CALL] Memecah hasil ekstraksi halaman menjadi daftar chunk per Pasal
            pasal_chunks = split_by_pasal(pages)
            print(
                f"[INFO] Ditemukan {len(pasal_chunks)} bagian/Pasal dari {total_pages} halaman."
            )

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
            for idx, chunk in enumerate(pasal_chunks):
                content = chunk["content"]
                page_num = chunk["page_number"]
                section_title = chunk["section_title"]

                # [CALL] Memanggil generate_embedding() untuk mengubah teks Pasal jadi vektor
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
                        section_title,
                        page_num,
                        content,
                        len(content.split()),
                        embedding_vec,
                    ),
                )
                inserted_chunks += 1

        conn.commit()
        print(
            f"[SUKSES] {file_path.name}: {inserted_chunks} chunk Pasal tersimpan ke database."
        )


# ==============================================================================
# FUNCTION: run_batch_ingestion()
# Tujuan: Memindai folder 'data/raw_pdfs' untuk mencari semua file .pdf,
#         lalu memprosesnya satu per satu menggunakan ingest_pdf().
# Dipanggil oleh:
#   - src/ingest.py -> blok utama 'if __name__ == "__main__":' saat menjalankan
#                      perintah 'python -m src.ingest' di terminal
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


if __name__ == "__main__":
    run_batch_ingestion()