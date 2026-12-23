"""
ML Challenge 2026 - Entity Resolution Baseline Pipeline

Features:
1. Country-partitioned blocking (guarantees cross-country separation).
2. Legal suffix & noise stripping text normalization.
3. Fast inverted token index for high-speed candidate retrieval.
4. RapidFuzz similarity scoring with precision-tuned thresholding for F_0.5.
5. Generates both matching_results.tsv and candidate_pairs.tsv.
6. Supports both local validation (--mode val) and test submission generation (--mode test).
"""

import os
import re
import sys
import argparse
import polars as pl
from collections import defaultdict
from rapidfuzz import fuzz

LEGAL_SUFFIXES = re.compile(
    r"\b(pvt|private|ltd|limited|corp|corporation|inc|incorporated|llc|co|company|sa|sarl|gmbh|llp)\b",
    re.IGNORECASE,
)
NON_ALPHANUM = re.compile(r"[^a-z0-9\s]")

def normalize_text(text):
    """Normalize names: lowercase, strip legal suffixes, remove punctuation."""
    if not text or text == "None":
        return ""
    text = text.lower()
    text = LEGAL_SUFFIXES.sub("", text)
    text = NON_ALPHANUM.sub(" ", text)
    tokens = text.split()
    return " ".join(tokens)

def get_blocking_tokens(normalized_name):
    """Extract blocking tokens: words with length >= 3 plus 3-character prefixes."""
    words = [w for w in normalized_name.split() if len(w) >= 3]
    tokens = set(words)
    # Add prefix n-grams for typo resilience
    for w in words:
        if len(w) >= 4:
            tokens.add(w[:4])
    return tokens

def compute_macro_f05(predictions, ground_truth, s1_ids):
    """
    Computes the exact Macro-averaged F_0.5 score as defined in the challenge:
    F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)
    Singletons:
      - Empty ground truth and empty prediction: score = 1.0
      - Empty ground truth and non-empty prediction: score = 0.0
    """
    scores = []
    for s1_id in s1_ids:
        true_set = set(ground_truth.get(s1_id, []))
        pred_set = set(predictions.get(s1_id, []))

        # Singleton handling
        if not true_set:
            if not pred_set:
                scores.append(1.0)
            else:
                scores.append(0.0)
            continue

        if not pred_set:
            scores.append(0.0)
            continue

        tp = len(true_set.intersection(pred_set))
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if (0.25 * precision + recall) == 0:
            scores.append(0.0)
        else:
            f05 = (1.25 * precision * recall) / (0.25 * precision + recall)
            scores.append(f05)

    return sum(scores) / len(scores) if scores else 0.0

def run_entity_resolution(s1_records, s2_records, s3_records, match_threshold=84, max_candidates=40):
    """
    Runs country-partitioned inverted indexing and RapidFuzz matching.
    Returns:
      candidates_dict: {s1_id: [candidate_ids]}
      matches_dict:    {s1_id: [matched_ids]}
    """
    # 1. Group records by country
    print("  [1/4] Normalizing records and partitioning by country...")
    country_groups = defaultdict(lambda: {"S1": [], "Aux": []})

    for r in s1_records:
        norm_name = normalize_text(r["business_name"])
        country_groups[r["country"]]["S1"].append({
            "id": r["entity_id"],
            "name": norm_name,
            "addr": normalize_text(r["business_address"]),
            "tokens": get_blocking_tokens(norm_name)
        })

    for r in s2_records:
        norm_name = normalize_text(r["business_name"])
        country_groups[r["country"]]["Aux"].append({
            "id": r["entity_id"],
            "name": norm_name,
            "addr": normalize_text(r["business_address"]),
            "tokens": get_blocking_tokens(norm_name)
        })

    for r in s3_records:
        norm_name = normalize_text(r["business_name"])
        country_groups[r["country"]]["Aux"].append({
            "id": r["entity_id"],
            "name": norm_name,
            "addr": normalize_text(r["business_address"]),
            "tokens": get_blocking_tokens(norm_name)
        })

    candidates_dict = defaultdict(list)
    matches_dict = defaultdict(list)

    # 2. Process each country independently
    print(f"  [2/4] Processing {len(country_groups)} country groups...")
    for country, group in country_groups.items():
        s1_list = group["S1"]
        aux_list = group["Aux"]
        if not s1_list:
            continue

        print(f"     -> Country '{country}': {len(s1_list):,d} S1 entities vs {len(aux_list):,d} S2/S3 records")

        # Build Inverted Token Index on auxiliary records
        inverted_index = defaultdict(list)
        for idx, rec in enumerate(aux_list):
            for t in rec["tokens"]:
                inverted_index[t].append(idx)

        # Query S1 entities
        for s1_rec in s1_list:
            s1_id = s1_rec["id"]
            s1_name = s1_rec["name"]
            s1_addr = s1_rec["addr"]

            # Find candidate indices by token overlap
            cand_vote = defaultdict(int)
            for t in s1_rec["tokens"]:
                for c_idx in inverted_index.get(t, []):
                    cand_vote[c_idx] += 1

            if not cand_vote:
                candidates_dict[s1_id] = []
                matches_dict[s1_id] = []
                continue

            # Keep top candidates sorted by token overlap
            sorted_candidates = sorted(cand_vote.keys(), key=lambda k: cand_vote[k], reverse=True)[:max_candidates]

            cand_ids = []
            matched_ids = []

            for c_idx in sorted_candidates:
                c_rec = aux_list[c_idx]
                cand_ids.append(c_rec["id"])

                # Pairwise Fuzzy Similarity
                name_score = fuzz.token_sort_ratio(s1_name, c_rec["name"])

                # Address bonus / penalty if both present
                combined_score = name_score
                if s1_addr and c_rec["addr"]:
                    addr_score = fuzz.token_set_ratio(s1_addr, c_rec["addr"])
                    combined_score = 0.65 * name_score + 0.35 * addr_score

                # Precision-heavy threshold for F_0.5
                if combined_score >= match_threshold:
                    matched_ids.append(c_rec["id"])

            candidates_dict[s1_id] = cand_ids
            matches_dict[s1_id] = matched_ids

    return candidates_dict, matches_dict

def main():
    parser = argparse.ArgumentParser(description="Entity Resolution Baseline Pipeline")
    parser.add_argument("--mode", choices=["val", "test"], default="val", help="Run local validation or test inference")
    parser.add_argument("--sample-size", type=int, default=5000, help="Number of S1 samples for fast validation")
    parser.add_argument("--threshold", type=float, default=82.0, help="Matching similarity threshold")
    parser.add_argument("--output-dir", default="output", help="Directory for output TSVs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "val":
        print("=== RUNNING LOCAL VALIDATION MODE ===")
        # Load validation ground truth
        print("Loading train_ground_truth.tsv...")
        gt_df = pl.read_csv("dataset/train/train_ground_truth.tsv", separator="\t")

        # Sample S1 entities for validation
        if args.sample_size and args.sample_size < len(gt_df):
            print(f"Sampling {args.sample_size:,d} entities for validation...")
            val_gt_sample = gt_df.sample(n=args.sample_size, seed=42)
        else:
            val_gt_sample = gt_df

        val_s1_ids = set(val_gt_sample["source1_entity_id"])
        gt_map = {}
        for r in val_gt_sample.iter_rows(named=True):
            m = r["matched_entity_ids"]
            gt_map[r["source1_entity_id"]] = [x.strip() for x in m.split(",")] if m else []

        # Load S1 records
        print("Loading train_source1.tsv...")
        s1_df = pl.read_csv("dataset/train/train_source1.tsv", separator="\t").filter(
            pl.col("entity_id").is_in(list(val_s1_ids))
        )
        s1_records = s1_df.to_dicts()

        # Load Auxiliary S2 & S3 records (matching targets + background sample for realistic candidate retrieval)
        print("Loading S2 and S3 auxiliary records...")
        all_targets = set()
        for tlist in gt_map.values():
            all_targets.update(tlist)

        s2_df = pl.read_csv("dataset/train/train_source2.tsv", separator="\t")
        s3_df = pl.read_csv("dataset/train/train_source3.tsv", separator="\t")

        # Take target records + 100k background records for fast & realistic test
        s2_filter = s2_df.filter(pl.col("entity_id").is_in(list(all_targets)))
        s3_filter = s3_df.filter(pl.col("entity_id").is_in(list(all_targets)))

        s2_bg = s2_df.sample(n=min(50000, len(s2_df)), seed=42)
        s3_bg = s3_df.sample(n=min(50000, len(s3_df)), seed=42)

        s2_eval = pl.concat([s2_filter, s2_bg]).unique(subset=["entity_id"]).to_dicts()
        s3_eval = pl.concat([s3_filter, s3_bg]).unique(subset=["entity_id"]).to_dicts()

        print(f"Running ER resolution on {len(s1_records):,d} S1 records...")
        cand_dict, pred_dict = run_entity_resolution(s1_records, s2_eval, s3_eval, match_threshold=args.threshold)

        # Evaluate F_0.5 score
        macro_f05 = compute_macro_f05(pred_dict, gt_map, list(val_s1_ids))
        print("\n" + "=" * 60)
        print(f"  VALIDATION RESULTS (Threshold = {args.threshold})")
        print(f"  Macro-averaged F_0.5 Score: {macro_f05:.4f}")
        print("=" * 60)

    elif args.mode == "test":
        print("=== RUNNING FULL TEST INFERENCE MODE ===")
        print("Loading test_source1.tsv, test_source2.tsv, test_source3.tsv...")
        s1_df = pl.read_csv("dataset/test/test_source1.tsv", separator="\t")
        s2_df = pl.read_csv("dataset/test/test_source2.tsv", separator="\t")
        s3_df = pl.read_csv("dataset/test/test_source3.tsv", separator="\t")

        s1_records = s1_df.to_dicts()
        s2_records = s2_df.to_dicts()
        s3_records = s3_df.to_dicts()

        print(f"Resolving {len(s1_records):,d} test S1 entities...")
        cand_dict, pred_dict = run_entity_resolution(s1_records, s2_records, s3_records, match_threshold=args.threshold)

        matching_file = os.path.join(args.output_dir, "matching_results.tsv")
        candidate_file = os.path.join(args.output_dir, "candidate_pairs.tsv")

        print(f"Writing {matching_file}...")
        with open(matching_file, "w", encoding="utf-8") as fm:
            fm.write("source1_entity_id\tmatched_entity_ids\n")
            for r in s1_records:
                s1_id = r["entity_id"]
                matches = ",".join(pred_dict.get(s1_id, []))
                fm.write(f"{s1_id}\t{matches}\n")

        print(f"Writing {candidate_file}...")
        with open(candidate_file, "w", encoding="utf-8") as fc:
            fc.write("source1_entity_id\tcandidate_entity_ids\n")
            for r in s1_records:
                s1_id = r["entity_id"]
                cands = ",".join(cand_dict.get(s1_id, []))
                fc.write(f"{s1_id}\t{cands}\n")

        print("\nValidating generated submission with utils/validate_submission.py...")
        os.system(f"python utils/validate_submission.py --matching {matching_file} --candidate {candidate_file} --test-dir dataset/test")

if __name__ == "__main__":
    main()
