"""
predict_v2.py - Fixed test inference pipeline for ML Challenge 2026.

Uses train_model_v2.py functions and model payload.
Correctly calls extract_features with all 6 required arguments.
Handles France (unseen country) by keeping it in its own partition.
"""

import os
import sys
import pickle
import re
from collections import defaultdict
import numpy as np
import polars as pl
import xgboost as xgb

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from train_model_v2 import (
    normalize_text, get_blocking_keys, extract_features,
    FEATURE_NAMES, build_candidate_pairs,
)


def fallback_keys(name, addr):
    keys = set()
    if name:
        toks = [t for t in name.split() if len(t) >= 3]
        informative = [t for t in toks if t not in {"the","and","new","all","store","shop","services","company","center","centre","hotel","restaurant","mart","traders","agency","industries","group","india","usa","france","paris","mumbai","chennai","delhi"}]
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


def make_record(entity_id, business_name, business_address, country):
    raw_addr = business_address or ""
    n = normalize_text(business_name)
    a = normalize_text(raw_addr)
    return {
        "id": entity_id,
        "name": n,
        "addr": a,
        "raw_addr": raw_addr,
        "country": country or "US",
        "keys": get_blocking_keys(n, a),
        "fallback_keys": fallback_keys(n, a),
    }


def build_fallback_index(aux_list):
    idx = defaultdict(list)
    for i, rec in enumerate(aux_list):
        for k in rec.get("fallback_keys", set()):
            idx[k].append(i)
    return idx


def fallback_candidates(s1_rec, aux_list, fb_index, max_candidates):
    from rapidfuzz import fuzz
    votes = defaultdict(int)
    for k in s1_rec.get("fallback_keys", set()):
        for i in fb_index.get(k, []):
            votes[i] += 1
    if not votes:
        return []
    ranked = sorted(votes.items(), key=lambda kv: (kv[1], fuzz.token_set_ratio(s1_rec["name"], aux_list[kv[0]]["name"])), reverse=True)
    return [i for i, _ in ranked[:max_candidates]]


def run_inference(test_dir="dataset/test", output_dir="output", model_path="model_v2.pkl",
                  max_candidates=50, batch_size=100000, min_primary=2):
    print("="*70)
    print("  FIXED TEST INFERENCE - predict_v2.py")
    print("="*70)

    if not os.path.exists(model_path):
        print(f"ERROR: model not found: {model_path}"); sys.exit(1)

    with open(model_path, "rb") as f:
        payload = pickle.load(f)

    required = ["model","model_lgb","best_blend","best_th","best_delta","best_guard"]
    missing = [k for k in required if k not in payload]
    if missing:
        print(f"ERROR: model missing keys: {missing}"); sys.exit(1)

    model_xgb = payload["model"]
    model_lgb_obj = payload["model_lgb"]
    blend_w = float(payload["best_blend"])
    th_base = float(payload["best_th"])
    delta_gap = float(payload["best_delta"])
    single_guard = float(payload["best_guard"])
    idf_table = payload.get("idf_table", {})
    default_idf = float(payload.get("default_idf", 13.0))

    print(f"Decision engine: blend={blend_w:.2f} | th={th_base:.2f} | delta={delta_gap:.2f} | guard={single_guard:.2f}")

    os.makedirs(output_dir, exist_ok=True)

    s1_df = pl.read_csv(os.path.join(test_dir, "test_source1.tsv"), separator="\t")
    s2_df = pl.read_csv(os.path.join(test_dir, "test_source2.tsv"), separator="\t")
    s3_df = pl.read_csv(os.path.join(test_dir, "test_source3.tsv"), separator="\t")
    all_s1_ids = s1_df["entity_id"].to_list()
    print(f"Test: S1={len(s1_df):,} | S2={len(s2_df):,} | S3={len(s3_df):,}")

    country_data = defaultdict(lambda: {"s1": [], "aux": [], "s1_keys": set()})

    for r in s1_df.iter_rows(named=True):
        rec = make_record(r["entity_id"], r.get("business_name"), r.get("business_address"), r.get("country"))
        c = rec["country"]
        country_data[c]["s1"].append(rec)
        country_data[c]["s1_keys"].update(rec["keys"])

    for c, data in country_data.items():
        print(f"Country {c!r}: {len(data['s1']):,} S1 | {len(data['s1_keys']):,} primary keys")

    for label, df in (("S2", s2_df), ("S3", s3_df)):
        for r in df.iter_rows(named=True):
            c = r.get("country") or "US"
            if c not in country_data:
                continue
            active = country_data[c]["s1_keys"]
            rec = make_record(r["entity_id"], r.get("business_name"), r.get("business_address"), c)
            if rec["keys"] & active:
                country_data[c]["aux"].append(rec)

    for c, data in country_data.items():
        print(f"Country {c!r}: {len(data['aux']):,} aux retained")

    all_candidates = {}
    all_matched = {}
    ci = FEATURE_NAMES.index("digit_conflict")
    ha = FEATURE_NAMES.index("has_both_addr")
    sc = FEATURE_NAMES.index("state_conflict")
    snc = FEATURE_NAMES.index("street_num_conflict")

    for country, data in country_data.items():
        s1_list = data["s1"]
        aux_list = data["aux"]
        if not s1_list:
            continue

        print(f"\nProcessing {country!r}: S1={len(s1_list):,} | Aux={len(aux_list):,}")

        primary = build_candidate_pairs(s1_list, aux_list, max_candidates=max_candidates)
        fb_index = build_fallback_index(aux_list)

        pair_list = []
        preds_by_s1 = defaultdict(list)

        for s1_rec in s1_list:
            sid = s1_rec["id"]
            primary_pairs = primary.get(sid, [])
            primary_indices = [i for i, _, _ in primary_pairs]

            if len(primary_pairs) < min_primary:
                fb_idx = fallback_candidates(s1_rec, aux_list, fb_index, max_candidates)
                merged = list(primary_indices)
                seen = set(merged)
                for i in fb_idx:
                    if i not in seen:
                        merged.append(i)
                        seen.add(i)
                    if len(merged) >= max_candidates:
                        break
                cand_votes = {i: v for i, v, _ in primary_pairs}
                for i in merged:
                    if i not in cand_votes:
                        cand_votes[i] = 1
                final_pairs = [(i, cand_votes[i], rank+1) for rank, i in enumerate(merged[:max_candidates])]
            else:
                final_pairs = primary_pairs

            all_candidates[sid] = [aux_list[i]["id"] for i, _, _ in final_pairs]

            for i, vc, rk in final_pairs:
                feat = extract_features(s1_rec, aux_list[i], vc, rk, idf_table, default_idf)
                pair_list.append((sid, aux_list[i]["id"], feat))

        if not pair_list:
            for r in s1_list:
                all_matched[r["id"]] = []
            continue

        print(f"  Scoring {len(pair_list):,} pairs...")
        probs = []
        for start in range(0, len(pair_list), batch_size):
            batch = pair_list[start:start+batch_size]
            X = np.asarray([p[2] for p in batch], dtype=np.float32)
            dx = xgb.DMatrix(X, feature_names=FEATURE_NAMES)
            px = np.asarray(model_xgb.predict(dx))
            if model_lgb_obj is not None and lgb is not None:
                plgb = np.asarray(model_lgb_obj.predict(X))
                p = blend_w * px + (1.0 - blend_w) * plgb
            else:
                p = px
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
                    req_th = th_base
                    if feat[ci] > 0.5 or feat[sc] > 0.5 or feat[snc] > 0.5:
                        req_th = min(0.99, th_base + 0.20)
                    elif feat[ha] <= 0.5:
                        req_th = th_base + 0.05
                    if pk >= req_th and (p1 - pk) <= delta_gap:
                        matched.append(cid)
            all_matched[sid] = matched

    for sid in all_s1_ids:
        all_candidates.setdefault(sid, [])
        all_matched.setdefault(sid, [])

    n_s1 = len(all_s1_ids)
    with_cands = sum(bool(all_candidates[s]) for s in all_s1_ids)
    with_matches = sum(bool(all_matched[s]) for s in all_s1_ids)
    total_links = sum(len(all_matched[s]) for s in all_s1_ids)
    print(f"\nS1 with candidates: {with_cands:,}/{n_s1:,} ({100*with_cands/n_s1:.2f}%)")
    print(f"S1 with matches: {with_matches:,}/{n_s1:,} ({100*with_matches/n_s1:.2f}%)")
    print(f"Total predicted links: {total_links:,}")

    matching_path = os.path.join(output_dir, "matching_results.tsv")
    candidate_path = os.path.join(output_dir, "candidate_pairs.tsv")

    with open(matching_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for sid in all_s1_ids:
            f.write(f"{sid}\t{','.join(all_matched[sid])}\n")

    with open(candidate_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for sid in all_s1_ids:
            f.write(f"{sid}\t{','.join(all_candidates[sid])}\n")

    print(f"\nWrote: {matching_path}")
    print(f"Wrote: {candidate_path}")

    validator = os.path.join("utils", "validate_submission.py")
    if os.path.exists(validator):
        print("\nRunning validator...")
        rc = os.system(f'python "{validator}" --matching "{matching_path}" --candidate "{candidate_path}" --test-dir "{test_dir}"')
        print("Validator exit code:", rc)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="dataset/test")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model-path", default="model_v2.pkl")
    ap.add_argument("--max-candidates", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=100000)
    ap.add_argument("--min-primary", type=int, default=2)
    args = ap.parse_args()
    run_inference(args.test_dir, args.output_dir, args.model_path, args.max_candidates, args.batch_size, args.min_primary)