#!/usr/bin/env python3
"""
Google Colab All-in-One Audit Script for Points 2, 3, and 4:
  - Point 2: Full 33-project BM25 baseline (exact same 9,279 test queries, seed=42)
  - Point 3: Real CUDA peak VRAM (`torch.cuda.max_memory_allocated()`) & per-stage timings
  - Point 4: Real Priority Triage re-ranking experiment (`S_triage = 0.7*S_cos + 0.3*w_priority`)
  - Bonus : Jira `issue_link` type breakdown across all 33 SQLite databases

Usage on Google Colab:
  !pip install -q rank_bm25 sentence-transformers tqdm
  !python colab_audit_33_bm25_vram_triage.py --data_dir /content/dataverse_files --out_dir ./audit_results_33
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader import load_project_from_sqlite, list_available_projects
from src.gpu_embedder import GPUEmbedder
from src.gpu_retriever import GPURetriever
from src.evaluator import SEOSSEvaluator

try:
    from rank_bm25 import BM25Okapi
except ImportError as exc:
    raise ImportError("Please install rank_bm25 first: pip install -q rank_bm25") from exc


PRIORITY_WEIGHTS = {
    "blocker": 1.0,
    "critical": 0.8,
    "major": 0.5,
    "minor": 0.2,
    "trivial": 0.1,
}


def tokenize(text: str):
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def map_priority_weight(raw_priority) -> tuple[str, float]:
    val = str(raw_priority or "").strip()
    key = val.lower()
    if key in PRIORITY_WEIGHTS:
        return key.title(), PRIORITY_WEIGHTS[key]
    return "Other", 0.1


def read_priority_and_link_types(db_path: str):
    """Safely extracts issue priority map and issue_link type counts from SQLite."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Inspect issue table columns
    issue_cols = {row[1].lower(): row[1] for row in cur.execute("PRAGMA table_info(issue)").fetchall()}
    prio_map = {}
    if "priority" in issue_cols:
        pcol = issue_cols["priority"]
        for iid, pr in cur.execute(f"SELECT issue_id, {pcol} FROM issue").fetchall():
            prio_map[str(iid)] = map_priority_weight(pr)

    # Inspect issue_link table columns for link types
    link_cols = {row[1].lower(): row[1] for row in cur.execute("PRAGMA table_info(issue_link)").fetchall()}
    link_type_counts = Counter()
    for cand_col in ("name", "type", "link_type"):
        if cand_col in link_cols:
            lcol = link_cols[cand_col]
            for (ltype,) in cur.execute(f"SELECT {lcol} FROM issue_link").fetchall():
                link_type_counts[str(ltype or "Unspecified").strip()] += 1
            break

    conn.close()
    return prio_map, link_type_counts


def bootstrap_summary(df: pd.DataFrame, metric_cols, weight_col="evaluated_queries", n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    df20 = df[df[weight_col] >= 20]
    w = df[weight_col].to_numpy(dtype=float)

    rows = []
    for col in metric_cols:
        v = df[col].to_numpy(dtype=float)
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        b_m = v[idx].mean(axis=1)

        v20 = df20[col].to_numpy(dtype=float)
        idx20 = rng.integers(0, len(v20), size=(n_boot, len(v20))) if len(v20) else idx
        b_m20 = v20[idx20].mean(axis=1) if len(v20) else b_m

        w_pt = float(np.sum(v * w) / np.sum(w))
        b_w = np.sum(v[idx] * w[idx], axis=1) / np.sum(w[idx], axis=1)

        rows.append({
            "metric": col,
            "macro_all_33": round(float(v.mean()), 4),
            "macro_all_ci95": f"[{np.percentile(b_m, 2.5):.4f}, {np.percentile(b_m, 97.5):.4f}]",
            "macro_n20": round(float(v20.mean()) if len(v20) else float(v.mean()), 4),
            "macro_n20_ci95": f"[{np.percentile(b_m20, 2.5):.4f}, {np.percentile(b_m20, 97.5):.4f}]",
            "micro_weighted": round(w_pt, 4),
            "micro_weighted_ci95": f"[{np.percentile(b_w, 2.5):.4f}, {np.percentile(b_w, 97.5):.4f}]",
        })
    return pd.DataFrame(rows)


def evaluate_high_risk_subset(df_top20: pd.DataFrame, gt_map: dict, prio_map: dict, rank_col: str):
    """Evaluates Recall@5, Recall@10, MRR specifically on Blocker/Critical ground-truth links."""
    r5_list, r10_list, mrr_list = [], [], []
    high_risk_targets = {iid for iid, (lbl, _) in prio_map.items() if lbl in ("Blocker", "Critical")}

    for qid, grp in df_top20.groupby("source_id"):
        hr_true = gt_map.get(qid, set()) & high_risk_targets
        if not hr_true:
            continue
        sorted_cands = grp.sort_values(rank_col)["target_id"].tolist()
        r5_list.append(len(set(sorted_cands[:5]) & hr_true) / len(hr_true))
        r10_list.append(len(set(sorted_cands[:10]) & hr_true) / len(hr_true))
        rr = 0.0
        for r_idx, cid in enumerate(sorted_cands, start=1):
            if cid in hr_true:
                rr = 1.0 / r_idx
                break
        mrr_list.append(rr)

    return {
        "hr_queries": len(r5_list),
        "HR_Recall@5": round(float(np.mean(r5_list)) if r5_list else 0.0, 4),
        "HR_Recall@10": round(float(np.mean(r10_list)) if r10_list else 0.0, 4),
        "HR_MRR": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder containing the 33 *.sqlite3 files")
    parser.add_argument("--out_dir", default="./audit_results_33")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--chunk_size", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--projects", default="all", help="Comma list or 'all'")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    projects = list_available_projects(args.data_dir)
    if args.projects.lower() != "all":
        req = {p.strip() for p in args.projects.split(",") if p.strip()}
        projects = [p for p in projects if p in req]
    print(f"Queued projects ({len(projects)}): {projects}")

    # Fresh GPUEmbedder with NO disk cache so cold encode time & encode peak VRAM are truly measured
    embedder = GPUEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device=device,
        use_fp16=(device == "cuda"),
        batch_size=args.batch_size,
        cache_dir=None,
    )
    retriever = GPURetriever(device=device, chunk_size=args.chunk_size, top_k=20)
    evaluator = SEOSSEvaluator(k_values=[1, 3, 5, 10, 20])

    bm25_rows, gpu_vram_rows, triage_rows = [], [], []
    total_link_types = Counter()
    overall_t0 = time.time()

    for idx, proj in enumerate(projects, start=1):
        db_path = os.path.join(args.data_dir, f"{proj}.sqlite3")
        t_load0 = time.time()
        ds = load_project_from_sqlite(db_path, random_seed=42)
        if ds is None or ds.num_total_links == 0:
            continue
        prio_map, link_cnts = read_priority_and_link_types(db_path)
        total_link_types.update(link_cnts)
        load_sec = round(time.time() - t_load0, 3)

        cand_ids = list(ds.issues.keys())
        cand_texts = [ds.get_issue_text(cid) for cid in cand_ids]
        gt_map = ds.ground_truth_map
        query_ids = [qid for qid in ds.test_issue_ids if qid in gt_map]
        if not query_ids:
            continue
        id_to_idx = {cid: i for i, cid in enumerate(cand_ids)}

        # --------------------------------------------------------------
        # POINT 2: BM25 Baseline (all candidates, exact same test queries)
        # --------------------------------------------------------------
        t_bm0 = time.time()
        bm25 = BM25Okapi([tokenize(t) for t in cand_texts])
        bm_flat = []
        for qid in query_ids:
            scores = bm25.get_scores(tokenize(ds.get_issue_text(qid))).astype(float)
            if qid in id_to_idx:
                scores[id_to_idx[qid]] = -1e9
            k = min(20, len(scores))
            top_idx = np.argpartition(-scores, kth=k - 1)[:k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            true_t = gt_map.get(qid, set())
            for rank_i, ti in enumerate(top_idx, start=1):
                cid = cand_ids[int(ti)]
                bm_flat.append({
                    "source_id": qid,
                    "target_id": cid,
                    "similarity": float(scores[int(ti)]),
                    "rank": rank_i,
                    "is_linked": 1 if cid in true_t else 0,
                })
        bm_df = pd.DataFrame(bm_flat)
        bm_m = evaluator.evaluate_pipeline(bm_df, gt_map, threshold=0.5, total_candidates_pool=len(cand_ids))["ranking"]
        bm25_sec = round(time.time() - t_bm0, 3)
        bm25_rows.append({
            "project": proj,
            "total_issues": len(cand_ids),
            "evaluated_queries": bm_m["Evaluated_Queries"],
            "elapsed_sec": bm25_sec,
            "Recall@1": bm_m["Recall@1"],
            "Recall@5": bm_m["Recall@5"],
            "Recall@10": bm_m["Recall@10"],
            "Recall@20": bm_m["Recall@20"],
            "Precision@1": bm_m["Precision@1"],
            "MRR": bm_m["MRR"],
            "MAP": bm_m["MAP"],
        })

        # --------------------------------------------------------------
        # POINT 3: GPU Dense Encoding + Retrieval + REAL Peak VRAM Logging
        # --------------------------------------------------------------
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t_enc0 = time.time()
        cand_emb = embedder.encode_texts(cand_texts, show_progress=False)
        encode_sec = round(time.time() - t_enc0, 3)
        encode_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0

        q_indices = [id_to_idx[q] for q in query_ids]
        q_emb = cand_emb[q_indices]

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_ret0 = time.time()
        ret_res = retriever.retrieve_top_k(
            q_emb, cand_emb, query_ids, cand_ids, filter_self=True, top_k=20, show_progress=False
        )
        retrieve_sec = round(time.time() - t_ret0, 3)
        retrieve_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0

        t_ev0 = time.time()
        dense_df = retriever.flatten_to_dataframe(ret_res, gt_map)
        dense_eval = evaluator.evaluate_pipeline(dense_df, gt_map, threshold=0.5, total_candidates_pool=len(cand_ids))
        dense_r = dense_eval["ranking"]
        dense_c = dense_eval["classification"]
        eval_sec = round(time.time() - t_ev0, 3)

        gpu_vram_rows.append({
            "project": proj,
            "total_issues": len(cand_ids),
            "evaluated_queries": dense_r["Evaluated_Queries"],
            "load_sec": load_sec,
            "encode_sec": encode_sec,
            "retrieve_sec": retrieve_sec,
            "eval_sec": eval_sec,
            "dense_total_sec": round(load_sec + encode_sec + retrieve_sec + eval_sec, 3),
            "encode_peak_vram_mb": encode_peak_mb,
            "retrieve_peak_vram_mb": retrieve_peak_mb,
            "max_peak_vram_mb": max(encode_peak_mb, retrieve_peak_mb),
            "Recall@10": dense_r["Recall@10"],
            "MRR": dense_r["MRR"],
            "Cond_Recall": dense_c["Recall"],
        })

        # --------------------------------------------------------------
        # POINT 4: Priority Triage Re-Ranking Experiment (alpha = 0.7)
        # --------------------------------------------------------------
        dense_df["w_priority"] = dense_df["target_id"].map(lambda cid: prio_map.get(str(cid), ("Other", 0.1))[1])
        dense_df["s_triage"] = args.alpha * dense_df["similarity"] + (1.0 - args.alpha) * dense_df["w_priority"]
        dense_df["triage_rank"] = (
            dense_df.sort_values(["source_id", "s_triage"], ascending=[True, False])
            .groupby("source_id")
            .cumcount() + 1
        )
        tr_r = evaluator.compute_ranking_metrics(
            dense_df, gt_map, score_column="s_triage", rank_column="triage_rank", total_candidates_pool=len(cand_ids)
        )
        hr_base = evaluate_high_risk_subset(dense_df, gt_map, prio_map, rank_col="rank")
        hr_tri = evaluate_high_risk_subset(dense_df, gt_map, prio_map, rank_col="triage_rank")

        triage_rows.append({
            "project": proj,
            "evaluated_queries": dense_r["Evaluated_Queries"],
            "hr_queries": hr_base["hr_queries"],
            "Base_R@5": dense_r["Recall@5"],
            "Triage_R@5": tr_r["Recall@5"],
            "Base_MRR": dense_r["MRR"],
            "Triage_MRR": tr_r["MRR"],
            "Base_P@1": dense_r["Precision@1"],
            "Triage_P@1": tr_r["Precision@1"],
            "Base_HR_R@5": hr_base["HR_Recall@5"],
            "Triage_HR_R@5": hr_tri["HR_Recall@5"],
            "Base_HR_MRR": hr_base["HR_MRR"],
            "Triage_HR_MRR": hr_tri["HR_MRR"],
        })

        print(
            f"[{idx:2d}/{len(projects)}] {proj:24s} | Q={len(query_ids):4d} | "
            f"BM25 R@10={bm_m['Recall@10']:.3f} vs MiniLM R@10={dense_r['Recall@10']:.3f} | "
            f"PeakVRAM={max(encode_peak_mb, retrieve_peak_mb):.1f} MB | "
            f"HR_R@5: {hr_base['HR_Recall@5']:.3f}->{hr_tri['HR_Recall@5']:.3f}"
        )

    # Save CSVs & Bootstrap Summaries
    df_bm = pd.DataFrame(bm25_rows)
    df_gpu = pd.DataFrame(gpu_vram_rows)
    df_tr = pd.DataFrame(triage_rows)

    df_bm.to_csv(os.path.join(args.out_dir, "bm25_per_project_33.csv"), index=False)
    df_gpu.to_csv(os.path.join(args.out_dir, "gpu_timing_and_vram_33.csv"), index=False)
    df_tr.to_csv(os.path.join(args.out_dir, "priority_triage_experiment_33.csv"), index=False)

    bm_boot = bootstrap_summary(df_bm, ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "Precision@1", "MRR", "MAP"])
    bm_boot.to_csv(os.path.join(args.out_dir, "bm25_bootstrap_summary.csv"), index=False)

    summary = {
        "total_projects": len(df_bm),
        "total_queries": int(df_bm["evaluated_queries"].sum()),
        "total_audit_wall_sec": round(time.time() - overall_t0, 2),
        "dense_stage_sums_sec": {
            "load": round(float(df_gpu["load_sec"].sum()), 2),
            "cold_encode": round(float(df_gpu["encode_sec"].sum()), 2),
            "retrieve": round(float(df_gpu["retrieve_sec"].sum()), 2),
            "eval": round(float(df_gpu["eval_sec"].sum()), 2),
        },
        "global_peak_vram_mb": round(float(df_gpu["max_peak_vram_mb"].max()), 2),
        "max_retrieve_vram_mb": round(float(df_gpu["retrieve_peak_vram_mb"].max()), 2),
        "bm25_summary": bm_boot.to_dict(orient="records"),
        "triage_macro_means": {
            "Base_R@5": round(float(df_tr["Base_R@5"].mean()), 4),
            "Triage_R@5": round(float(df_tr["Triage_R@5"].mean()), 4),
            "Base_MRR": round(float(df_tr["Base_MRR"].mean()), 4),
            "Triage_MRR": round(float(df_tr["Triage_MRR"].mean()), 4),
            "Base_HR_R@5": round(float(df_tr[df_tr["hr_queries"] > 0]["Base_HR_R@5"].mean()), 4),
            "Triage_HR_R@5": round(float(df_tr[df_tr["hr_queries"] > 0]["Triage_HR_R@5"].mean()), 4),
        },
        "issue_link_type_counts": dict(total_link_types.most_common()),
    }
    with open(os.path.join(args.out_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY SAVED TO", args.out_dir, "===")
    print("BM25 Bootstrap Summary:\n", bm_boot.to_string(index=False))
    print("\nDense GPU Stage Sums (sec):", summary["dense_stage_sums_sec"])
    print("Peak Measured CUDA VRAM (MB):", summary["global_peak_vram_mb"], "| Retrieval Peak Max (MB):", summary["max_retrieve_vram_mb"])
    print("Triage Experiment Means (alpha=0.7):", summary["triage_macro_means"])
    print("Top Link Types:", list(total_link_types.most_common(10)))


if __name__ == "__main__":
    main()
