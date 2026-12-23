"""
Fixed test inference pipeline for Amazon ML Challenge 2026.

Fixes compared with the previous predict_submission.py:
1. Uses the saved XGBoost + LightGBM blend used during validation.
2. Reads best_blend / best_th / best_delta / best_guard from the model payload.
3. Preserves raw_addr and country, which extract_features() needs for ZIP/state/street features.
4. Uses a two-pass blocking strategy: original blocking first, then a conservative
   fallback blocking index for S1 records with no/too-few candidates.
5. Prints candidate coverage diagnostics before writing the submission.
6. Applies the same state/street conflict rules used during validation.
"""

import os
import sys
import pickle
import argparse
import re
from collections import defaultdict

import numpy as np
import polars as pl
import xgboost as xgb

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from train_model import (
    normalize_text,
    get_blocking_keys,
    extract_features,
    FEATURE_NAMES,
    build_candidate_pairs,
)


def fallback_keys(name, addr):
    """Conservative secondary blocking keys used only when primary blocking is weak."""
    keys = set()
    if name:
        toks = [t for t in name.split() if len(t) >= 3]
        # Prefer informative tokens; otherwise use the longest token.
        informative = [t for t in toks if t not in {
            "the", "and", "new", "all", "store", "shop", "services",
            "company", "center", "centre", "hotel", "restaurant", "mart",
            "traders", "agency", "industries", "group", "india", "usa",
            "france", "paris", "mumbai", "chennai", "delhi"
        }]
        chosen = sorted(informative or toks, key=lambda x: (-len(x), x))[:2]
        for t in chosen:
            keys.add(f"fb_p4_{t[:4]}")
            keys.add(f"fb_s4_{t[-4:]}")
        compact = re.sub(r"[^a-z0-9]", "", name)
        if len(compact) >= 5:
            keys.add(f"fb_sq5_{compact[:5]}")
    if addr:
        aw = [w for w in addr.split() if len(w) >= 5 and not w.isdigit()]
        for w in aw[:2]:
            keys.add(f"fb_a5_{w[:5]}")
    return keys


def add_record(country_data, source_id, country, name, addr):
    n_name = normalize_text(name)
    n_addr = normalize_text(addr)
    keys = get_blocking_keys(n_name, n_addr)
    fb_keys = fallback_keys(n_name, n_addr)
    rec = {
        "id": source_id,
        "name": n_name,
        "addr": n_addr,
        "raw_addr": addr or "",
        "country": country or "US",
        "keys": keys,
        "fallback_keys": fb_keys,
    }
    return rec


def build_fallback_index(aux_list):
    idx = defaultdict(list)
    for i, rec in enumerate(aux_list):
        for k in rec.get("fallback_keys", set()):
            idx[k].append(i)
    return idx


def fallback_candidates(s1_rec, aux_list, fb_index, max_candidates):
    votes = defaultdict(int)
    for k in s1_rec.get("fallback_keys", set()):
        for i in fb_index.get(k, []):
            votes[i] += 1
    if not votes:
        return []

    # Rank by fallback-key votes, then by cheap name similarity. This is only a
    # recovery pass, so keep it bounded.
    from rapidfuzz import fuzz
    ranked = sorted(
        votes.items(),
        key=lambda kv: (
            kv[1],
            fuzz.token_set_ratio(s1_rec["name"], aux_list[kv[0]]["name"]),
        ),
        reverse=True,
    )
    return [i for i, _ in ranked[:max_candidates]]


def run_test_inference(
    test_dir="dataset/test",
    output_dir="output",
    model_path="model_xgb.pkl",
    max_candidates=50,
    batch_size=100000,
    min_primary_candidates=2,
):
    print("=" * 70, flush=True)
    print("  FIXED FULL TEST INFERENCE PIPELINE", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(model_path):
        print(f"ERROR: model file not found: {model_path}", flush=True)
        sys.exit(1)

    with open(model_path, "rb") as f:
        payload = pickle.load(f)

    required = ["model", "model_lgb", "best_blend", "best_th", "best_delta", "best_guard"]
    missing = [k for k in required if k not in payload]
    if missing:
        print(f"ERROR: model payload is missing required keys: {missing}", flush=True)
        print("Train using the current train_model.py first; do not use scratch_model.pkl.", flush=True)
        sys.exit(1)

    model_xgb = payload["model"]
    model_lgb = payload["model_lgb"]
    blend_w = float(payload["best_blend"])
    th_base = float(payload["best_th"])
    delta_gap = float(payload["best_delta"])
    single_guard = float(payload["best_guard"])
    idf_table = payload.get("idf_table", {})
    default_idf = float(payload.get("default_idf", 13.0))

    if lgb is None:
        print("ERROR: lightgbm is not installed, but the trained payload requires it.", flush=True)
        sys.exit(1)

    print(
        f"Decision engine: blend={blend_w:.2f} | threshold={th_base:.2f} | "
        f"delta={delta_gap:.2f} | guard={single_guard:.2f}",
        flush=True,
    )

    os.makedirs(output_dir, exist_ok=True)
    matching_path = os.path.join(output_dir, "matching_results.tsv")
    candidate_path = os.path.join(output_dir, "candidate_pairs.tsv")

    # ------------------------------------------------------------------
    # Load test data
    # ------------------------------------------------------------------
    s1_df = pl.read_csv(os.path.join(test_dir, "test_source1.tsv"), separator="\t")
    s2_df = pl.read_csv(os.path.join(test_dir, "test_source2.tsv"), separator="\t")
    s3_df = pl.read_csv(os.path.join(test_dir, "test_source3.tsv"), separator="\t")

    all_s1_test_ids = s1_df["entity_id"].to_list()
    print(f"Test S1={len(s1_df):,} | S2={len(s2_df):,} | S3={len(s3_df):,}", flush=True)

    # ------------------------------------------------------------------
    # Build country-partitioned S1 records and active key sets
    # ------------------------------------------------------------------
    country_data = defaultdict(lambda: {"s1": [], "aux": [], "s1_keys": set()})

    for r in s1_df.iter_rows(named=True):
        rec = add_record(
            country_data,
            r["entity_id"],
            r.get("country"),
            r.get("business_name"),
            r.get("business_address"),
        )
        c = rec["country"]
        country_data[c]["s1"].append(rec)
        country_data[c]["s1_keys"].update(rec["keys"])

    for c, data in country_data.items():
        print(
            f"Country {c!r}: {len(data['s1']):,} S1 | "
            f"{len(data['s1_keys']):,} primary active keys",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Active-key filtering for auxiliary records. This keeps memory bounded.
    # ------------------------------------------------------------------
    for label, df in (("S2", s2_df), ("S3", s3_df)):
        for r in df.iter_rows(named=True):
            c = r.get("country") or "US"
            if c not in country_data:
                continue
            active = country_data[c]["s1_keys"]
            rec = add_record(
                country_data,
                r["entity_id"],
                c,
                r.get("business_name"),
                r.get("business_address"),
            )
            if rec["keys"] & active:
                country_data[c]["aux"].append(rec)

    for c, data in country_data.items():
        print(f"Country {c!r}: retained {len(data['aux']):,} auxiliary records", flush=True)

    # ------------------------------------------------------------------
    # Candidate generation + scoring
    # ------------------------------------------------------------------
    all_candidates = {}
    all_matched = {}
    conflict_idx = FEATURE_NAMES.index("digit_conflict")
    has_addr_idx = FEATURE_NAMES.index("has_both_addr")
    state_conflict_idx = FEATURE_NAMES.index("state_conflict")
    street_conflict_idx = FEATURE_NAMES.index("street_num_conflict")

    total_primary_nonempty = 0
    total_fallback_used = 0
    total_pairs = 0
    total_matches = 0

    for country, data in country_data.items():
        s1_list = data["s1"]
        aux_list = data["aux"]
        if not s1_list:
            continue

        print(
            f"\nProcessing {country!r}: S1={len(s1_list):,} | Aux={len(aux_list):,}",
            flush=True,
        )

        primary = build_candidate_pairs(s1_list, aux_list, max_candidates=max_candidates)
        fb_index = build_fallback_index(aux_list)

        pair_list = []
        preds_by_s1 = defaultdict(list)

        for s1_rec in s1_list:
            sid = s1_rec["id"]
            primary_pairs = primary.get(sid, [])
            primary_indices = [i for i, _, _ in primary_pairs]

            # Recover S1 records with no/very weak primary blocking.
            if len(primary_pairs) < min_primary_candidates:
                fb_indices = fallback_candidates(
                    s1_rec,
                    aux_list,
                    fb_index,
                    max_candidates=max_candidates,
                )
                merged = list(primary_indices)
                seen = set(merged)
                for i in fb_indices:
                    if i not in seen:
                        merged.append(i)
                        seen.add(i)
                    if len(merged) >= max_candidates:
                        break

                # Reconstruct vote/rank for the expanded set.
                cand_votes = defaultdict(int)
                for i, vote, _rank in primary_pairs:
                    cand_votes[i] = vote
                for i in merged:
                    if i not in cand_votes:
                        cand_votes[i] = 1

                final_pairs = [
                    (i, cand_votes[i], rank + 1)
                    for rank, i in enumerate(merged[:max_candidates])
                ]
                if len(final_pairs) > len(primary_pairs):
                    total_fallback_used += 1
            else:
                final_pairs = primary_pairs

            if primary_pairs:
                total_primary_nonempty += 1

            cand_ids = [aux_list[i]["id"] for i, _, _ in final_pairs]
            all_candidates[sid] = cand_ids

            for i, vote_cnt, rank in final_pairs:
                feat = extract_features(
                    s1_rec,
                    aux_list[i],
                    vote_cnt,
                    rank,
                    idf_table,
                    default_idf,
                )
                pair_list.append((sid, aux_list[i]["id"], feat))

        total_pairs += len(pair_list)

        if not pair_list:
            for r in s1_list:
                all_matched[r["id"]] = []
            continue

        print(f"Scoring {len(pair_list):,} candidate pairs with XGB + LightGBM...", flush=True)
        probs = []
        for start in range(0, len(pair_list), batch_size):
            batch = pair_list[start:start + batch_size]
            X = np.asarray([p[2] for p in batch], dtype=np.float32)
            dx = xgb.DMatrix(X, feature_names=FEATURE_NAMES)
            px = np.asarray(model_xgb.predict(dx))
            plgb = np.asarray(model_lgb.predict(X))
            p = blend_w * px + (1.0 - blend_w) * plgb
            probs.extend(p.tolist())

        for (sid, cid, feat), p in zip(pair_list, probs):
            preds_by_s1[sid].append((cid, float(p), feat))

        for r in s1_list:
            sid = r["id"]
            cands = preds_by_s1.get(sid, [])
            cands.sort(key=lambda x: x[1], reverse=True)
            matched = []

            if cands and cands[0][1] >= single_guard:
                p1 = cands[0][1]
                for cid, pk, feat in cands:
                    is_conflict = feat[conflict_idx] > 0.5
                    has_addr = feat[has_addr_idx] > 0.5
                    state_conflict = feat[state_conflict_idx] > 0.5
                    street_conflict = feat[street_conflict_idx] > 0.5

                    req_th = th_base
                    if is_conflict or state_conflict or street_conflict:
                        req_th = 0.99
                    elif not has_addr:
                        req_th = max(0.92, th_base + 0.05)

                    if pk >= req_th and (p1 - pk) <= delta_gap:
                        matched.append(cid)

            all_matched[sid] = matched
            total_matches += len(matched)

    # Ensure every S1 has entries.
    for sid in all_s1_test_ids:
        all_candidates.setdefault(sid, [])
        all_matched.setdefault(sid, [])

    s1_with_candidates = sum(bool(all_candidates[sid]) for sid in all_s1_test_ids)
    s1_with_matches = sum(bool(all_matched[sid]) for sid in all_s1_test_ids)
    n_s1 = len(all_s1_test_ids)

    print("\n" + "=" * 70)
    print("CANDIDATE / PREDICTION COVERAGE DIAGNOSTICS")
    print(f"S1 entities                         : {n_s1:,}")
    print(f"S1 with primary candidates          : {total_primary_nonempty:,} ({100*total_primary_nonempty/n_s1:.3f}%)")
    print(f"S1 recovered/expanded by fallback   : {total_fallback_used:,} ({100*total_fallback_used/n_s1:.3f}%)")
    print(f"S1 with final candidates            : {s1_with_candidates:,} ({100*s1_with_candidates/n_s1:.3f}%)")
    print(f"Total candidate pairs               : {total_pairs:,}")
    print(f"S1 with predicted matches           : {s1_with_matches:,} ({100*s1_with_matches/n_s1:.3f}%)")
    print(f"Total predicted match links         : {total_matches:,}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Write exact required TSVs.
    # ------------------------------------------------------------------
    with open(matching_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for sid in all_s1_test_ids:
            f.write(f"{sid}\t{','.join(all_matched[sid])}\n")

    with open(candidate_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for sid in all_s1_test_ids:
            f.write(f"{sid}\t{','.join(all_candidates[sid])}\n")

    print(f"Wrote: {matching_path}")
    print(f"Wrote: {candidate_path}")

    # Official validator, if present.
    validator = os.path.join("utils", "validate_submission.py")
    if os.path.exists(validator):
        cmd = (
            f'python "{validator}" --matching "{matching_path}" '
            f'--candidate "{candidate_path}" --test-dir "{test_dir}"'
        )
        print("\nRunning official submission validator...")
        rc = os.system(cmd)
        print("Validator exit code:", rc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="dataset/test")
    ap.add_argument("--output-dir", default="output_fixed")
    ap.add_argument("--model-path", default="model_xgb.pkl")
    ap.add_argument("--max-candidates", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=100000)
    ap.add_argument("--min-primary-candidates", type=int, default=2)
    args = ap.parse_args()

    run_test_inference(
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        max_candidates=args.max_candidates,
        batch_size=args.batch_size,
        min_primary_candidates=args.min_primary_candidates,
    )
