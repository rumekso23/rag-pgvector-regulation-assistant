import json
from pathlib import Path
from src.retriever import hybrid_search

GOLDEN_DATASET_PATH = Path("tests/golden_dataset.json")


def evaluate(top_k: int = 5):
    if not GOLDEN_DATASET_PATH.exists():
        print(f"[ERROR] File {GOLDEN_DATASET_PATH} tidak ditemukan.")
        return

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    total = len(dataset)
    if total == 0:
        print("[ERROR] golden_dataset.json masih kosong.")
        return

    hit_at_3 = 0
    hit_at_5 = 0
    mrr_total = 0.0

    print(f"=== Evaluasi RAG Baseline ({total} Pertanyaan) ===\n")

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        expected_pages = item["expected_pages"]
        topic = item.get("topic", "-")

        # Panggil hybrid_search langsung dari src/retriever.py
        results = hybrid_search(question, top_k=top_k)
        returned_pages = [r["page_number"] for r in results]

        # Cek posisi (rank) halaman yang diharapkan (cocokkan salah satu elemen list)
        rank = None
        for pos, page in enumerate(returned_pages, start=1):
            if page in expected_pages:
                rank = pos
                break

        if rank is not None:
            if rank <= 3:
                hit_at_3 += 1
            if rank <= 5:
                hit_at_5 += 1
            mrr_total += 1.0 / rank

        status = f"HIT @{rank}" if rank else "MISS"
        print(f"[{idx:02d}/{total:02d}] {status:<7} | Topik: {topic}")
        print(f"        Tanya   : {question}")
        print(f"        Target  : Hal. {expected_pages} | Ditemukan: {returned_pages}\n")

    hit_rate_3 = (hit_at_3 / total) * 100
    hit_rate_5 = (hit_at_5 / total) * 100
    mrr_score = mrr_total / total

    print("=========================================")
    print("         RINGKASAN SKOR BASELINE         ")
    print("=========================================")
    print(f"Total Pertanyaan : {total}")
    print(f"Hit Rate @3      : {hit_at_3}/{total} ({hit_rate_3:.1f}%)")
    print(f"Hit Rate @5      : {hit_at_5}/{total} ({hit_rate_5:.1f}%)")
    print(f"MRR              : {mrr_score:.3f}")
    print("=========================================")


if __name__ == "__main__":
    evaluate(top_k=5)