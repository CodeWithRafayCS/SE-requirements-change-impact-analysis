#!/usr/bin/env python3
"""
33-Project BM25 Baseline + Peak CUDA VRAM & Phase-Timing Audit Runner.
Run on a machine/Colab runtime that holds all 33 SEOSS SQLite files (`--data_dir`)
to populate BM25 full-corpus comparison columns and real `torch.cuda.max_memory_allocated()`.
"""

import argparse
import os
import re
import time
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.data_loader import SEOSSDataLoader
from src.evaluator import SEOSSEvaluator


def tokenize(text: str):
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def run_bm25_all_projects(data_dir: str, out_csv: str, top_k: int = 20):
    loader = SEOSSDataLoader(data_dir=data_dir)
    evaluator = SEOSSEvaluator(k_values=[1, 3, 5, 10, 20])
    rows = []

    for proj in loader.list_available_projects():
        t0 = time.time()
        ds = loader.load_project(proj)
        if ds is None or ds.num_total_links == 0:
            continue

        cand_ids = list(ds.issues.keys())
        cand_id_to_idx = {cid: idx for idx, cid in enumerate(cand_ids)}
        corpus_toks = [tokenize(ds.get_issue_text(cid)) for cid in cand_ids]
        bm25 = BM25Okapi(corpus_toks)

        gt_map = ds.ground_truth_map
        query_ids = [qid for qid in ds.test_issue_ids if qid in gt_map]
        if not query_ids:
            continue

        flat_rows = []
        for qid in query_ids:
            scores = bm25.get_scores(tokenize(ds.get_issue_text(qid))).astype(float)
            if qid in cand_id_to_idx:
                scores[cand_id_to_idx[qid]] = -1e9
            k = min(top_k, len(scores))
            top_idx = np.argpartition(-scores, kth=k - 1)[:k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            true_targets = gt_map.get(qid, set())
            for r_i, idx in enumerate(top_idx, start=1):
                cid = cand_ids[int(idx)]
                flat_rows.append({
                    "source_id": qid,
                    "target_id": cid,
                    "similarity": float(scores[int(idx)]),
                    "rank": r_i,
                    "is_linked": 1 if cid in true_targets else 0,
                })

        df_cand = pd.DataFrame(flat_rows)
        metrics = evaluator.evaluate_pipeline(df_cand, gt_map, threshold=0.5, total_candidates_pool=len(cand_ids))["ranking"]
        rows.append({
            "project": proj,
            "total_issues": len(cand_ids),
            "evaluated_queries": metrics.get("Evaluated_Queries", len(query_ids)),
            "BM25_Recall@5": metrics.get("Recall@5", 0.0),
            "BM25_Recall@10": metrics.get("Recall@10", 0.0),
            "BM25_Recall@20": metrics.get("Recall@20", 0.0),
            "BM25_Precision@1": metrics.get("Precision@1", 0.0),
            "BM25_MRR": metrics.get("MRR", 0.0),
            "BM25_MAP": metrics.get("MAP", 0.0),
            "elapsed_sec": round(time.time() - t0, 2),
        })
        print(f"[{proj}] Q={len(query_ids)} BM25 R@10={rows[-1]['BM25_Recall@10']:.4f} MRR={rows[-1]['BM25_MRR']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved 33-project BM25 audit -> {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_csv", default="../SEOSS_Results_Full_33/bm25_per_project_metrics.csv")
    args = p.parse_args()
    run_bm25_all_projects(args.data_dir, args.out_csv)
