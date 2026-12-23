import os
import sys
import gc
import re
import argparse
from collections import defaultdict

import polars as pl
import numpy as np
import xgboost as xgb
import joblib

from train_model import normalize_text, extract_features, FEATURE_NAMES

MAX_CANDIDATES = 50
CHUNK_SIZE = 250_000
BLEND_W = 0.70
BASE_THRESHOLD = 0.92
DELTA_GAP = 0.08
SINGLETON_GUARD = 0.80


def norm_fast(s):
    if s is None:
        return ""
    return normalize_text(str(s))


def make_keys(name, address):
    n = norm_fast(name)
    a = norm_fast(address)
    keys = set()

    if n:
        keys.add("n:" + n)
        for t in n.split():
            if len(t) >= 3:
                keys.add("nt:" + t)
        if len(n) >= 4:
            keys.add("p4:" + n[:4])
            keys.add("s4:" + n[-4:])

    if a:
        keys.add("a:" + a)
        for t in a.split():
            if len(t) >= 3:
                keys.add("at:" + t)
        nums = re.findall(r"\d+", a)
        if nums:
            keys.add("num:" + nums[0])

    return keys


def resolve_columns(df, source_label):
    cols = df.columns
    lower = {c.strip().lower(): c for c in cols}

    def pick(candidates, contains=None):
        for c in candidates:
            if c in lower:
                return lower[c]
        if contains:
            for c in cols:
                cl = c.strip().lower()
                if any(x in cl for x in contains):
                    return c
        return None

    id_col = pick(
        ["id", "entity_id", "record_id", "business_id",
         "source1_id", "source2_id", "source3_id"],
        ["_id", "id"]
    )
    name_col = pick(
        ["name", "business_name", "entity_name", "company_name"],
        ["name"]
    )
    addr_col = pick(
        ["address", "business_address", "entity_address"],
        ["address"]
    )
    country_col = pick(
        ["country", "country_code", "nation"],
        ["country", "nation"]
    )

    if id_col is None:
        id_col = cols[0]

    if name_col is None:
        raise RuntimeError(
            f"{source_label}: could not identify name column. Columns: {cols}"
        )

    if addr_col is None:
        # Some challenge files may not have address; use empty values.
        addr_col = None

    print(
        f"{source_label} columns -> "
        f"id={id_col!r}, name={name_col!r}, "
        f"address={addr_col!r}, country={country_col!r}"
    )

    return id_col, name_col, addr_col, country_col


def load_s1(path):
    df = pl.read_csv(
        path, separator="\t", infer_schema_length=1000, low_memory=True
    )
    print(f"S1 loaded: {df.height:,}")

    id_col, name_col, addr_col, country_col = resolve_columns(df, "S1")

    records = []
    active = defaultdict(set)

    for r in df.iter_rows(named=True):
        sid = str(r[id_col])
        country = str(r.get(country_col) or "US") if country_col else "US"
        name = r.get(name_col, "")
        address = r.get(addr_col, "") if addr_col else ""
        keys = make_keys(name, address)

        records.append({
            "id": sid,
            "country": country,
            "name": name,
            "address": address,
            "keys": keys,
        })

        for k in keys:
            active[country].add(k)

    return df, records, active


def scan_aux_file(path, source_name, active_keys):
    print(f"\nScanning {source_name}: {os.path.basename(path)}")

    sample = pl.read_csv(
        path, separator="\t", n_rows=5, infer_schema_length=1000
    )
    cols = sample.columns

    id_col, name_col, addr_col, country_col = resolve_columns(
        sample, source_name
    )

    wanted = [id_col, name_col]
    if addr_col:
        wanted.append(addr_col)
    if country_col:
        wanted.append(country_col)

    lf = pl.scan_csv(
        path, separator="\t", infer_schema_length=1000, low_memory=True
    ).select(wanted)

    candidate_rows = []
    offset = 0

    while True:
        chunk = lf.slice(offset, CHUNK_SIZE).collect()
        if chunk.height == 0:
            break

        offset += chunk.height

        for r in chunk.iter_rows(named=True):
            country = str(r.get(country_col) or "US") if country_col else "US"
            active = active_keys.get(country)
            if not active:
                continue

            name = r.get(name_col) or ""
            address = r.get(addr_col) or "" if addr_col else ""
            keys = make_keys(name, address)
            shared = keys & active

            if shared:
                candidate_rows.append({
                    "id": str(r[id_col]),
                    "country": country,
                    "name": name,
                    "address": address,
                    "keys": keys,
                    "source": source_name,
                    "shared": shared,
                })

        print(
            f"  scanned {offset:,} rows | retained {len(candidate_rows):,}",
            flush=True
        )

        del chunk
        gc.collect()

    return candidate_rows


def build_pairs(s1_records, aux_records):
    by_key = defaultdict(list)

    for idx, rec in enumerate(aux_records):
        for k in rec["keys"]:
            by_key[(rec["country"], k)].append(idx)

    pairs = defaultdict(dict)

    for s1 in s1_records:
        sid = s1["id"]
        votes = defaultdict(int)

        for k in s1["keys"]:
            for idx in by_key.get((s1["country"], k), []):
                votes[idx] += 1

        if not votes:
            continue

        ranked = sorted(votes.items(), key=lambda x: x[1], reverse=True)[:MAX_CANDIDATES]

        for idx, vote in ranked:
            aux = aux_records[idx]
            pairs[sid][aux["id"]] = (aux, vote)

    return pairs


def score_pairs(s1_records, pair_map, model_path):
    print("\nLoading model...")
    model_xgb = joblib.load(model_path)

    model_lgb = None
    if os.path.exists("model_lgb.pkl"):
        try:
            model_lgb = joblib.load("model_lgb.pkl")
        except Exception:
            pass

    print("Model loaded.")
    s1_by_id = {x["id"]: x for x in s1_records}
    predictions = {}

    total_pairs = sum(len(x) for x in pair_map.values())
    print(f"Total candidate pairs: {total_pairs:,}")

    done = 0

    for sid, candidates in pair_map.items():
        s1 = s1_by_id[sid]
        scored = []

        for aux, vote in candidates.values():
            aux_rec = {
                "id": aux["id"],
                "country": aux["country"],
                "name": aux["name"],
                "address": aux["address"],
                "keys": aux["keys"],
                "source": aux["source"],
                "raw_addr": aux["address"],
            }

            s1_rec = {
                "id": s1["id"],
                "country": s1["country"],
                "name": s1["name"],
                "address": s1["address"],
                "keys": s1["keys"],
                "raw_addr": s1["address"],
            }

            try:
                feat = extract_features(s1_rec, aux_rec)
                scored.append((aux_rec, feat))
            except Exception:
                continue

        if not scored:
            continue

        X = np.asarray([x[1] for x in scored], dtype=np.float32)
        dx = xgb.DMatrix(X, feature_names=FEATURE_NAMES)
        px = np.asarray(model_xgb.predict(dx))

        if model_lgb is not None:
            try:
                plgb = np.asarray(model_lgb.predict(X))
                probs = BLEND_W * px + (1.0 - BLEND_W) * plgb
            except Exception:
                probs = px
        else:
            probs = px

        order = np.argsort(-probs)
        best_i = int(order[0])
        best_p = float(probs[best_i])
        second_p = float(probs[order[1]]) if len(order) > 1 else 0.0
        gap = best_p - second_p

        if best_p >= SINGLETON_GUARD and best_p >= BASE_THRESHOLD and gap >= DELTA_GAP:
            predictions[sid] = scored[best_i][0]["id"]

        done += 1
        if done % 10_000 == 0:
            print(
                f"  scored {done:,} S1 | matches {len(predictions):,}",
                flush=True
            )

    return predictions


def write_outputs(s1_df, predictions, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    matching_path = os.path.join(output_dir, "matching_results.tsv")
    candidate_path = os.path.join(output_dir, "candidate_pairs.tsv")

    # Re-detect the S1 ID column for output.
    s1_id_col, _, _, _ = resolve_columns(s1_df, "S1 output")

    with open(matching_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_id\tmatched_source2_id\n")
        for r in s1_df.select(s1_id_col).iter_rows():
            sid = str(r[0])
            f.write(f"{sid}\t{predictions.get(sid, '')}\n")

    with open(candidate_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_id\tcandidate_id\tcandidate_source\n")
        for sid, match in predictions.items():
            f.write(f"{sid}\t{match}\tS2/S3\n")

    print(f"\nmatching_results.tsv written: {s1_df.height:,} rows")
    print(f"Matches: {len(predictions):,}")
    print(f"Empty/singleton: {s1_df.height - len(predictions):,}")
    print(f"OUTPUT: {matching_path}")
    print(f"OUTPUT: {candidate_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="model_xgb_fixed.pkl")
    parser.add_argument("--output-dir", default="output_fast")
    args = parser.parse_args()

    test_dir = os.path.join(os.getcwd(), "dataset", "test")
    s1_path = os.path.join(test_dir, "test_source1.tsv")
    s2_path = os.path.join(test_dir, "test_source2.tsv")
    s3_path = os.path.join(test_dir, "test_source3.tsv")

    print("=" * 70)
    print(" FAST ENTITY RESOLUTION INFERENCE")
    print("=" * 70)
    print(
        f"Threshold={BASE_THRESHOLD} | Gap={DELTA_GAP} | "
        f"Guard={SINGLETON_GUARD}"
    )

    s1_df, s1_records, active_keys = load_s1(s1_path)

    s2 = scan_aux_file(s2_path, "S2", active_keys)
    print(f"\nS2 retained: {len(s2):,}")

    s3 = scan_aux_file(s3_path, "S3", active_keys)
    print(f"S3 retained: {len(s3):,}")

    aux = s2 + s3
    del s2, s3
    gc.collect()

    print("\nBuilding candidate pairs...")
    pair_map = build_pairs(s1_records, aux)

    candidate_s1 = len(pair_map)
    candidate_count = sum(len(x) for x in pair_map.values())

    print(f"S1 with candidates: {candidate_s1:,} / {len(s1_records):,}")
    print(f"Candidate pairs: {candidate_count:,}")

    predictions = score_pairs(s1_records, pair_map, args.model_path)

    write_outputs(s1_df, predictions, args.output_dir)
    print("\nDONE.")


if __name__ == "__main__":
    main()
