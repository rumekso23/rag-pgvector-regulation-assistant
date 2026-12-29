from google.genai import types
from src.config import ai_client, EMBEDDING_MODEL, CHAT_MODEL, get_db_connection

# Ambang batas jarak kosinus (cosine distance) hasil kalibrasi Sesi 3.1
# - Pertanyaan relevan (PP 35/2021): 0.1974 - 0.2625
# - Pertanyaan jebakan (Out-of-Domain): 0.3890 - 0.4318
DEFAULT_DISTANCE_THRESHOLD = 0.33

SYSTEM_PROMPT = """Anda adalah asisten analisis regulasi dan dokumen resmi yang akurat.
Aturan wajib dalam menjawab:
1. Jawab pertanyaan HANYA berdasarkan potongan dokumen (KONTEKS) yang diberikan di bawah ini.
2. JANGAN menggunakan pengetahuan luar atau mengarang informasi yang tidak tertulis di dalam konteks.
3. Setiap pernyataan atau aturan yang Anda kutip WAJIB disertai sitasi dengan format persis: [Sumber: nama_file, Hal. X].
4. Jika jawaban tidak ditemukan secara eksplisit di dalam konteks, katakan dengan tegas: "Maaf, informasi tersebut tidak ditemukan dalam dokumen rujukan yang tersedia."
5. Gunakan bahasa Indonesia yang jelas, terstruktur (gunakan poin-poin jika merinci syarat/ketentuan), dan mudah dipahami."""


# ==============================================================================
# FUNCTION: embed_query(query_text)
# Tujuan: Mengubah kalimat pertanyaan user menjadi 768 angka koordinat (vektor)
#         menggunakan mode RETRIEVAL_QUERY agar cocok dicocokkan dengan dokumen.
# Dipanggil oleh:
#   - src/retriever.py -> di awal fungsi hybrid_search()
# ==============================================================================
def embed_query(query_text: str) -> list[float]:
    response = ai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query_text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return response.embeddings[0].values


# ==============================================================================
# FUNCTION: hybrid_search(query_text, top_k, max_distance)
# Tujuan: Mencari top_k (default 5) potongan halaman paling relevan di PostgreSQL
#         dengan menggabungkan skor jarak vektor (<=>) dan kata kunci (tsvector)
#         melalui rumus Reciprocal Rank Fusion (RRF), serta menyaring hasil
#         berdasarkan similarity threshold (max_distance) agar pertanyaan di luar
#         dokumen langsung mengembalikan daftar kosong [].
# Dipanggil oleh:
#   - src/retriever.py -> di awal fungsi ask_rag()
#   - tests/evaluate.py & tests/check_threshold.py
# ==============================================================================
def hybrid_search(
    query_text: str,
    top_k: int = 5,
    max_distance: float = DEFAULT_DISTANCE_THRESHOLD,
) -> list[dict]:
    # [CALL] Memanggil embed_query() untuk mendapatkan vektor dari pertanyaan user
    query_vec = embed_query(query_text)

    sql = """
    WITH semantic_search AS (
        SELECT 
            c.chunk_id,
            (c.embedding <=> %s::vector) AS cosine_distance,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rank_semantic
        FROM document_chunks c
        WHERE (c.embedding <=> %s::vector) <= %s
        ORDER BY c.embedding <=> %s::vector
        LIMIT 20
    ),
    keyword_search AS (
        SELECT 
            c.chunk_id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(c.content_tsv, plainto_tsquery('indonesian', %s)) DESC
            ) AS rank_keyword
        FROM document_chunks c
        WHERE c.content_tsv @@ plainto_tsquery('indonesian', %s)
        ORDER BY rank_keyword
        LIMIT 20
    )
    SELECT 
        d.file_name,
        c.page_number,
        c.section_title,
        c.content,
        COALESCE(s.cosine_distance, 1.0) AS cosine_distance,
        COALESCE(1.0 / (60 + s.rank_semantic), 0.0) + 
        COALESCE(1.0 / (60 + k.rank_keyword), 0.0) AS rrf_score
    FROM document_chunks c
    JOIN documents d ON c.doc_id = d.doc_id
    JOIN semantic_search s ON c.chunk_id = s.chunk_id
    LEFT JOIN keyword_search k ON c.chunk_id = k.chunk_id
    ORDER BY rrf_score DESC
    LIMIT %s;
    """

    # [CALL] Memanggil get_db_connection() dari config.py untuk menjalankan SQL
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    query_vec,
                    query_vec,
                    query_vec,
                    max_distance,
                    query_vec,
                    query_text,
                    query_text,
                    top_k,
                ),
            )
            rows = cur.fetchall()

    results = []
    for row in rows:
        results.append(
            {
                "file_name": row[0],
                "page_number": row[1],
                "section_title": row[2],
                "content": row[3],
                "cosine_distance": float(row[4]),
                "rrf_score": float(row[5]),
            }
        )
    return results


# ==============================================================================
# FUNCTION: ask_rag(question, top_k)
# Tujuan: Fungsi orkestrator utama untuk menjawab pertanyaan:
#         1. Mengambil 5 halaman referensi terbaik lewat hybrid_search()
#         2. Jika kosong (gagal lolos threshold), langsung tolak (0 token LLM)
#         3. Merakit potongan halaman tersebut menjadi satu blok KONTEKS DOKUMEN
#         4. Mengirim konteks + pertanyaan + SYSTEM_PROMPT ke Gemini Chat
#         5. Mengembalikan jawaban akhir beserta daftar sumber rujukannya
# Dipanggil oleh:
#   - src/retriever.py -> di dalam loop terminal 'while True:' saat user mengetik
#                         pertanyaan, dan nantinya akan dipanggil oleh UI
#                         Streamlit (app.py) atau FastAPI (api.py).
# ==============================================================================
def ask_rag(question: str, top_k: int = 5) -> dict:
    # [CALL] Memanggil hybrid_search() untuk mencari rujukan di PostgreSQL
    contexts = hybrid_search(question, top_k=top_k)

    if not contexts:
        return {
            "answer": "Maaf, informasi tersebut tidak ditemukan dalam dokumen rujukan yang tersedia. (Ditolak oleh Similarity Threshold — 0 token LLM terpakai)",
            "sources": [],
        }

    formatted_context = "\n\n---\n\n".join(
        [
            f"[DOKUMEN: {c['file_name']} | HALAMAN: {c['page_number']}]\n{c['content']}"
            for c in contexts
        ]
    )

    user_prompt = f"""KONTEKS DOKUMEN:
{formatted_context}

PERTANYAAN PENGGUNA:
{question}"""

    response = ai_client.models.generate_content(
        model=CHAT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )

    return {
        "answer": response.text,
        "sources": contexts,
    }


# Entry point utama saat menjalankan 'python -m src.retriever'
if __name__ == "__main__":
    print("=== Uji Coba RAG PP 35 Tahun 2021 (Ketik 'exit' untuk keluar) ===")
    while True:
        q = input("\nPertanyaan Anda: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue

        # [CALL] Memanggil ask_rag() setiap kali user menekan Enter
        result = ask_rag(q)
        print("\n--- JAWABAN AI ---")
        print(result["answer"])
        print("\n--- RUJUKAN YANG DITEMUKAN ---")
        for src in result["sources"]:
            print(
                f"- {src['file_name']} (Hal. {src['page_number']}) | Dist: {src['cosine_distance']:.4f} | Skor RRF: {src['rrf_score']:.4f}"
            )