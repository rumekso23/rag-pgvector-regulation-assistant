import os
from dotenv import load_dotenv
from google import genai
import psycopg
from pgvector.psycopg import register_vector

# Membaca file .env saat modul ini pertama kali di-import
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not DATABASE_URL or not GEMINI_API_KEY:
    raise ValueError("Pastikan DATABASE_URL dan GEMINI_API_KEY sudah diisi di file .env")

# Objek client global yang dipakai ulang oleh ingest.py dan retriever.py
ai_client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


# ==============================================================================
# FUNCTION: get_db_connection()
# Tujuan: Membuka koneksi baru ke PostgreSQL Docker (port 5433) dan mendaftarkan
#         tipe data 'vector' agar Python list otomatis dikenali sebagai pgvector.
# Dipanggil oleh:
#   - src/ingest.py    -> di dalam fungsi ingest_pdf() (baris 49)
#   - src/retriever.py -> di dalam fungsi hybrid_search() (baris 74)
# ==============================================================================
def get_db_connection():
    conn = psycopg.connect(DATABASE_URL)
    register_vector(conn)
    return conn