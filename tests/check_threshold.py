import json
from pathlib import Path
from src.retriever import hybrid_search

GOLDEN_PATH = Path("tests/golden_dataset.json")

# Kelompok B: Pertanyaan jebakan (jelas-jelas di luar PP 35/2021)
OUT_OF_DOMAIN_QUESTIONS = [
    "Berapa tarif pajak penghasilan PPh 21 terbaru?",
    "Apa resep membuat rendang padang yang enak?",
    "Siapa pemenang Piala Dunia 2022?",
    "Bagaimana cara mengatasi error ORA-00942 di Oracle?",
    "Berapa suku bunga acuan Bank Indonesia saat ini?",
]


def check_distances():
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    in_domain_dists = []
    out_domain_dists = []

    print("=== KELOMPOK A: RELEVAN (PP 35/2021) ===")
    for i, item in enumerate(golden_data, 1):
        q = item["question"]
        results = hybrid_search(q, top_k=1)
        dist = results[0]["cosine_distance"] if results else 1.0
        in_domain_dists.append(dist)
        print(f"[{i:02d}] dist={dist:.4f} | {q}")

    print("\n=== KELOMPOK B: JEBAKAN (DI LUAR DOKUMEN) ===")
    for i, q in enumerate(OUT_OF_DOMAIN_QUESTIONS, 1):
        results = hybrid_search(q, top_k=1)
        dist = results[0]["cosine_distance"] if results else 1.0
        out_domain_dists.append(dist)
        print(f"[{i:02d}] dist={dist:.4f} | {q}")

    max_in = max(in_domain_dists)
    min_out = min(out_domain_dists)

    print("\n=== RINGKASAN UNTUK PENENTUAN THRESHOLD ===")
    print(f"Jarak TERJAUH Kelompok A (Relevan) : {max_in:.4f}")
    print(f"Jarak TERDEKAT Kelompok B (Jebakan): {min_out:.4f}")
    if max_in < min_out:
        suggested = (max_in + min_out) / 2
        print(f"Celah aman ditemukan! Rekomendasi threshold awal: {suggested:.4f}")
    else:
        print("Ada sedikit overlap antara Kelompok A dan B — mari kita lihat angkanya bersama.")


if __name__ == "__main__":
    check_distances()