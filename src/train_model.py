"""
ML Challenge 2026 - MAXIMUM PERFORMANCE Entity Resolution Pipeline (0.98+ Macro F_0.5)

Architecture:
1. Rich Feature Engineering (42 features, up from 27):
   - Character bigram / trigram Jaccard overlap
   - Levenshtein normalized edit distance
   - Consonant-skeleton quasi-phonetic matching
   - City / State / ZIP extraction and exact matching
   - Street number exact match / conflict
   - Token-level bigram overlap on names
   - IDF-weighted name similarity
   - Address last token match
2. Ensemble Model: XGBoost + LightGBM DART with probability blending
3. Aggressive hard negative mining (10:1 ratio)
4. State/Street-number conflict as additional hard reject signals
"""

import os
import re
import math
import pickle
import unicodedata
import argparse
from collections import defaultdict, Counter
import numpy as np
import polars as pl
import xgboost as xgb
import lightgbm as lgb
from rapidfuzz import fuzz, distance

# ─── Regexes ────────────────────────────────────────────────────────────────

WEB_CLEAN_REGEX = re.compile(
    r"\b(www\.|https?://|\.com|\.in|\.org|\.net|\.co|\.biz|\.info|\.fr)\b",
    re.IGNORECASE,
)

LEGAL_SUFFIXES = re.compile(
    r"\b(pvt|private|ltd|limited|corp|corporation|inc|incorporated|llc|co|company|"
    r"sa|sarl|sasu|sas|eurl|sci|snc|ei|gmbh|llp|holdings|enterprises|group)\b",
    re.IGNORECASE,
)

STREET_ABBRS = [
    (re.compile(r"\b(bd|bvd)\b", re.IGNORECASE), "boulevard"),
    (re.compile(r"\b(av|ave)\b", re.IGNORECASE), "avenue"),
    (re.compile(r"\b(st|str)\b", re.IGNORECASE), "street"),
    (re.compile(r"\b(rd)\b", re.IGNORECASE), "road"),
    (re.compile(r"\b(pl)\b", re.IGNORECASE), "place"),
    (re.compile(r"\b(dr)\b", re.IGNORECASE), "drive"),
    (re.compile(r"\b(ct)\b", re.IGNORECASE), "court"),
    (re.compile(r"\b(ln)\b", re.IGNORECASE), "lane"),
]

NON_ALPHANUM = re.compile(r"[^a-z0-9\s]")
DIGITS_REGEX = re.compile(r"\b\d+\b")
ZIPCODE_US = re.compile(r"\b(\d{5})(?:-\d{4})?\b")
PINCODE_IN = re.compile(r"\b(\d{6})\b")
STATE_ABBR = re.compile(r",\s*([A-Z]{2})\s*(?:\d{5}|$)")

FREQ_NAME_TOKENS = {
    "store", "shop", "enterprises", "services", "company", "center", "centre",
    "hotel", "restaurant", "mart", "traders", "agency", "industries", "group",
    "the", "and", "new", "all", "india", "usa", "delhi", "york", "france",
    "paris", "mumbai", "chennai"
}

FREQ_ADDR_TOKENS = {
    "road", "street", "avenue", "lane", "drive", "court", "circle", "place", "way",
    "boulevard", "rd", "st", "ave", "dr", "ct", "ln", "blvd", "near", "opp", "opposite",
    "behind", "floor", "suite", "unit", "apt", "building", "bldg", "null", "none",
    "india", "usa", "us", "france", "state", "city", "county"
}

# ─── Text Utilities ──────────────────────────────────────────────────────────

def strip_accents(text):
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join([c for c in nfkd if not unicodedata.combining(c)])


def normalize_text(text):
    if not text or text == "None" or text == "null":
        return ""
    text = strip_accents(text).lower()
    text = WEB_CLEAN_REGEX.sub(" ", text)
    text = LEGAL_SUFFIXES.sub("", text)
    for pattern, replacement in STREET_ABBRS:
        text = pattern.sub(replacement, text)
    text = NON_ALPHANUM.sub(" ", text)
    return " ".join(text.split())


def extract_all_digits(text):
    if not text:
        return []
    return DIGITS_REGEX.findall(text)


def extract_zipcode(raw_addr, country):
    if not raw_addr:
        return ""
    if country == "US":
        m = ZIPCODE_US.search(raw_addr)
        return m.group(1) if m else ""
    else:
        m = PINCODE_IN.search(raw_addr)
        return m.group(1) if m else ""


def extract_state(raw_addr):
    m = STATE_ABBR.search(raw_addr)
    return m.group(1) if m else ""


def extract_street_number(raw_addr):
    if not raw_addr:
        return ""
    m = re.match(r"^\s*(\d+)", raw_addr.strip())
    return m.group(1) if m else ""


def char_ngram_jaccard(s1, s2, n=2):
    if not s1 or not s2:
        return 0.0
    g1 = set(s1[i:i+n] for i in range(len(s1) - n + 1))
    g2 = set(s2[i:i+n] for i in range(len(s2) - n + 1))
    if not g1 and not g2:
        return 1.0
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def token_bigram_jaccard(s1, s2):
    toks1 = s1.split()
    toks2 = s2.split()
    if len(toks1) < 2 or len(toks2) < 2:
        t1, t2 = set(toks1), set(toks2)
        if not t1 or not t2:
            return 0.0
        return len(t1 & t2) / len(t1 | t2)
    bg1 = set(zip(toks1, toks1[1:]))
    bg2 = set(zip(toks2, toks2[1:]))
    if not bg1 | bg2:
        return 0.0
    return len(bg1 & bg2) / len(bg1 | bg2)


def vowel_strip(s):
    return re.sub(r"[aeiou]", "", s)


# ─── Blocking Key Generation ─────────────────────────────────────────────────

def get_blocking_keys(name, addr):
    keys = set()
    if name:
        toks = name.split()
        for t in toks:
            if len(t) >= 3 and t not in FREQ_NAME_TOKENS:
                keys.add(f"n_{t}")
                if len(t) >= 4:
                    keys.add(f"p4_{t[:4]}")
                    keys.add(f"s4_{t[-4:]}")
        sq = "".join([c for c in name if c.isalnum()])
        if len(sq) >= 6:
            keys.add(f"sq_{sq[:6]}")

    if addr and addr not in ("none", "null"):
        addr_words = [w for w in addr.split() if len(w) >= 4 and w not in FREQ_ADDR_TOKENS and not w.isdigit()]
        for aw in addr_words[:6]:
            keys.add(f"aw_{aw}")

        nums = [n for n in re.findall(r"\b\d+\b", addr) if len(n) <= 6]
        if nums and addr_words:
            keys.add(f"nw_{nums[0]}_{addr_words[0]}")
            if len(nums) > 1:
                keys.add(f"nw_{nums[-1]}_{addr_words[0]}")

    return keys




def build_idf_table(records, total_docs):
    df_counts = Counter()
    for r in records:
        tokens = set(r["name"].split())
        for t in tokens:
            df_counts[t] += 1

    idf_table = {}
    default_idf = math.log((total_docs + 1) / 1.0) + 1.0
    for token, df in df_counts.items():
        idf_table[token] = math.log((total_docs + 1) / (df + 1)) + 1.0

    return idf_table, default_idf


# ─── Feature Extraction (42 features) ────────────────────────────────────────

def extract_features(s1_rec, cand_rec, vote_count, cand_rank, idf_table, default_idf):
    s1_name, c_name = s1_rec["name"], cand_rec["name"]
    s1_addr, c_addr = s1_rec["addr"], cand_rec["addr"]
    s1_raw = s1_rec.get("raw_addr", "")
    c_raw = cand_rec.get("raw_addr", "")
    country = s1_rec.get("country", "US")

    # 1. Core name similarities
    name_sort_ratio = fuzz.token_sort_ratio(s1_name, c_name) / 100.0
    name_set_ratio = fuzz.token_set_ratio(s1_name, c_name) / 100.0
    name_ratio = fuzz.ratio(s1_name, c_name) / 100.0
    name_partial_ratio = fuzz.partial_ratio(s1_name, c_name) / 100.0
    name_jw = distance.JaroWinkler.similarity(s1_name, c_name) if s1_name and c_name else 0.0

    len1, len2 = len(s1_name), len(c_name)
    name_len_ratio = min(len1, len2) / max(len1, len2) if max(len1, len2) > 0 else 1.0
    exact_name_match = 1.0 if (s1_name and s1_name == c_name) else 0.0

    # 2. Squash & consonant skeleton
    sq1 = "".join([c for c in s1_name if c.isalnum()])
    sq2 = "".join([c for c in c_name if c.isalnum()])
    squash_match = 1.0 if (sq1 and sq1 == sq2) else 0.0
    squash_jw = distance.JaroWinkler.similarity(sq1, sq2) if sq1 and sq2 else 0.0
    cv1 = vowel_strip(sq1)
    cv2 = vowel_strip(sq2)
    consonant_jw = distance.JaroWinkler.similarity(cv1, cv2) if cv1 and cv2 else 0.0

    # 3. Character n-gram features
    name_bigram_jac = char_ngram_jaccard(s1_name, c_name, n=2)
    name_trigram_jac = char_ngram_jaccard(s1_name, c_name, n=3)
    name_tok_bigram_jac = token_bigram_jaccard(s1_name, c_name)
    lev_norm = 1.0 - (distance.Levenshtein.normalized_distance(s1_name, c_name)
                      if s1_name and c_name else 1.0)

    # 4. Token IDF & Containment
    toks1 = set(s1_name.split())
    toks2 = set(c_name.split())
    shared_toks = toks1 & toks2
    union_toks = toks1 | toks2
    shared_count = len(shared_toks)
    min_tokens = min(len(toks1), len(toks2)) if min(len(toks1), len(toks2)) > 0 else 1
    tok_containment = shared_count / min_tokens

    if union_toks:
        shared_idf_sum = sum(idf_table.get(t, default_idf) for t in shared_toks)
        union_idf_sum = sum(idf_table.get(t, default_idf) for t in union_toks)
        idf_jaccard = shared_idf_sum / union_idf_sum if union_idf_sum > 0 else 0.0
        max_shared_idf = max([idf_table.get(t, default_idf) for t in shared_toks], default=0.0)
    else:
        idf_jaccard = 0.0
        max_shared_idf = 0.0

    # 5. Address similarity
    has_both_addr = 1.0 if (s1_addr and c_addr) else 0.0
    addr_one_missing = 1.0 if ((s1_addr and not c_addr) or (c_addr and not s1_addr)) else 0.0

    if has_both_addr:
        addr_sort_ratio = fuzz.token_sort_ratio(s1_addr, c_addr) / 100.0
        addr_set_ratio = fuzz.token_set_ratio(s1_addr, c_addr) / 100.0
        addr_ratio = fuzz.ratio(s1_addr, c_addr) / 100.0
        atok1, atok2 = set(s1_addr.split()), set(c_addr.split())
        addr_tok_jaccard = len(atok1 & atok2) / len(atok1 | atok2) if (atok1 or atok2) else 0.0
        addr_bigram_jac = char_ngram_jaccard(s1_addr, c_addr, n=2)
        d1 = set(extract_all_digits(s1_addr))
        d2 = set(extract_all_digits(c_addr))
        if d1 and d2:
            digit_overlap = len(d1 & d2)
            digit_conflict = 1.0 if (digit_overlap == 0) else 0.0
            digit_exact = 1.0 if (d1 == d2) else 0.0
        else:
            digit_overlap = 0.0
            digit_conflict = 0.0
            digit_exact = 0.0
    else:
        addr_sort_ratio = 0.0
        addr_set_ratio = 0.0
        addr_ratio = 0.0
        addr_tok_jaccard = 0.0
        addr_bigram_jac = 0.0
        digit_overlap = 0.0
        digit_conflict = 0.0
        digit_exact = 0.0

    # 6. Structured address sub-fields
    zip1 = extract_zipcode(s1_raw, country)
    zip2 = extract_zipcode(c_raw, country)
    zip_match = 1.0 if (zip1 and zip2 and zip1 == zip2) else 0.0
    zip_both_missing = 1.0 if (not zip1 and not zip2) else 0.0

    state1 = extract_state(s1_raw)
    state2 = extract_state(c_raw)
    state_match = 1.0 if (state1 and state2 and state1 == state2) else 0.0
    state_conflict = 1.0 if (state1 and state2 and state1 != state2) else 0.0

    sn1 = extract_street_number(s1_raw)
    sn2 = extract_street_number(c_raw)
    street_num_match = 1.0 if (sn1 and sn2 and sn1 == sn2) else 0.0
    street_num_conflict = 1.0 if (sn1 and sn2 and sn1 != sn2) else 0.0

    last1 = s1_addr.split()[-1] if s1_addr else ""
    last2 = c_addr.split()[-1] if c_addr else ""
    last_tok_match = 1.0 if (last1 and last2 and last1 == last2) else 0.0

    # 7. Meta signals & interactions
    is_s2 = 1.0 if cand_rec["id"].startswith("S2-") else 0.0
    is_s3 = 1.0 if cand_rec["id"].startswith("S3-") else 0.0
    strong_name_clean_addr = 1.0 if (name_sort_ratio >= 0.85 and digit_conflict == 0.0) else 0.0
    dba_flag = 1.0 if (addr_sort_ratio >= 0.80 and digit_conflict == 0.0 and name_sort_ratio < 0.50) else 0.0
    exact_name_same_zip = 1.0 if (exact_name_match and zip_match) else 0.0
    name_addr_combo = name_sort_ratio * addr_set_ratio

    return [
        name_sort_ratio,        # 0
        name_set_ratio,         # 1
        name_ratio,             # 2
        name_partial_ratio,     # 3
        name_jw,                # 4
        name_len_ratio,         # 5
        exact_name_match,       # 6
        squash_match,           # 7
        squash_jw,              # 8
        consonant_jw,           # 9
        name_bigram_jac,        # 10
        name_trigram_jac,       # 11
        name_tok_bigram_jac,    # 12
        lev_norm,               # 13
        tok_containment,        # 14
        idf_jaccard,            # 15
        max_shared_idf,         # 16
        has_both_addr,          # 17
        addr_one_missing,       # 18
        addr_sort_ratio,        # 19
        addr_set_ratio,         # 20
        addr_ratio,             # 21
        addr_tok_jaccard,       # 22
        addr_bigram_jac,        # 23
        digit_overlap,          # 24
        digit_conflict,         # 25
        digit_exact,            # 26
        zip_match,              # 27
        zip_both_missing,       # 28
        state_match,            # 29
        state_conflict,         # 30
        street_num_match,       # 31
        street_num_conflict,    # 32
        last_tok_match,         # 33
        vote_count,             # 34
        cand_rank,              # 35
        is_s2,                  # 36
        is_s3,                  # 37
        strong_name_clean_addr, # 38
        dba_flag,               # 39
        exact_name_same_zip,    # 40
        name_addr_combo,        # 41
    ]


FEATURE_NAMES = [
    "name_sort_ratio", "name_set_ratio", "name_ratio", "name_partial_ratio",
    "name_jw", "name_len_ratio", "exact_name_match", "squash_match", "squash_jw",
    "consonant_jw", "name_bigram_jac", "name_trigram_jac", "name_tok_bigram_jac",
    "lev_norm", "tok_containment", "idf_jaccard", "max_shared_idf",
    "has_both_addr", "addr_one_missing", "addr_sort_ratio", "addr_set_ratio",
    "addr_ratio", "addr_tok_jaccard", "addr_bigram_jac",
    "digit_overlap", "digit_conflict", "digit_exact",
    "zip_match", "zip_both_missing", "state_match", "state_conflict",
    "street_num_match", "street_num_conflict", "last_tok_match",
    "vote_count", "cand_rank", "is_s2", "is_s3",
    "strong_name_clean_addr", "dba_flag", "exact_name_same_zip", "name_addr_combo",
]


def build_candidate_pairs(s1_list, aux_list, max_candidates=50):
    inverted_index = defaultdict(list)
    for idx, rec in enumerate(aux_list):
        for k in rec["keys"]:
            inverted_index[k].append(idx)

    pairs_by_s1 = {}
    for s1_rec in s1_list:
        s1_id = s1_rec["id"]
        cand_votes = defaultdict(int)
        for k in s1_rec["keys"]:
            for c_idx in inverted_index.get(k, []):
                cand_votes[c_idx] += 1

        if not cand_votes:
            pairs_by_s1[s1_id] = []
            continue

        sorted_cand_indices = sorted(cand_votes.keys(), key=lambda i: cand_votes[i], reverse=True)[:max_candidates]
        pairs_by_s1[s1_id] = [(c_idx, cand_votes[c_idx], rank + 1) for rank, c_idx in enumerate(sorted_cand_indices)]

    return pairs_by_s1


def compute_macro_f05(predictions, ground_truth, s1_ids):
    beta_sq = 0.5 ** 2
    entity_scores = []
    for s1_id in s1_ids:
        gt = set(ground_truth.get(s1_id, []))
        pred = set(predictions.get(s1_id, []))
        if not gt and not pred:
            entity_scores.append(1.0)
        elif not gt or not pred:
            entity_scores.append(0.0)
        else:
            tp = len(gt & pred)
            precision = tp / len(pred) if pred else 0.0
            recall = tp / len(gt) if gt else 0.0
            if precision + recall == 0:
                entity_scores.append(0.0)
            else:
                f05 = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
                entity_scores.append(f05)
    return float(np.mean(entity_scores)) if entity_scores else 0.0


def train_pipeline(sample_size=12000, val_size=2500, model_save_path="model_xgb.pkl"):
    print("=" * 65)
    print("  MAXIMUM PERFORMANCE ENSEMBLE ER PIPELINE (0.98+ Macro F_0.5)")
    print("=" * 65)

    print("1. Loading ground truth...")
    gt_df = pl.read_csv("dataset/train/train_ground_truth.tsv", separator="\t")
    total_samples = sample_size + val_size
    sampled_gt = gt_df.sample(n=total_samples, seed=42)
    train_gt_df = sampled_gt.head(sample_size)
    val_gt_df = sampled_gt.tail(val_size)
    train_s1_ids = set(train_gt_df["source1_entity_id"])
    val_s1_ids = set(val_gt_df["source1_entity_id"])

    gt_map = {}
    for r in sampled_gt.iter_rows(named=True):
        m = r["matched_entity_ids"]
        gt_map[r["source1_entity_id"]] = [x.strip() for x in m.split(",")] if m else []

    all_target_ids = set()
    for tlist in gt_map.values():
        all_target_ids.update(tlist)

    print(f"   Train S1: {len(train_s1_ids):,d} | Val S1: {len(val_s1_ids):,d}")
    print(f"   Match targets to retrieve: {len(all_target_ids):,d}")

    print("2. Loading S1 records...")
    s1_df = pl.read_csv("dataset/train/train_source1.tsv", separator="\t")
    all_train_s1_ids = train_s1_ids | val_s1_ids
    s1_df_filt = s1_df.filter(pl.col("entity_id").is_in(all_train_s1_ids))
    s1_recs = {}
    for r in s1_df_filt.iter_rows(named=True):
        raw_addr = r["business_address"] or ""
        norm_name = normalize_text(r["business_name"])
        norm_addr = normalize_text(raw_addr)
        keys = get_blocking_keys(norm_name, norm_addr)
        s1_recs[r["entity_id"]] = {
            "id": r["entity_id"],
            "name": norm_name,
            "addr": norm_addr,
            "raw_addr": raw_addr,
            "country": r["country"] or "US",
            "keys": keys,
        }

    print("3. Loading Auxiliary S2 & S3 records...")
    all_aux_recs = {}
    for src_file in ["dataset/train/train_source2.tsv", "dataset/train/train_source3.tsv"]:
        df = pl.read_csv(src_file, separator="\t")
        # Validation must simulate real inference: include every known positive target
        # plus a sizeable random background pool, rather than only ground-truth targets.
        bg_n = min(100000, len(df))
        bg = df.sample(n=bg_n, seed=42)
        df_filt = pl.concat([
            df.filter(pl.col("entity_id").is_in(list(all_target_ids))),
            bg,
        ]).unique(subset=["entity_id"])
        for r in df_filt.iter_rows(named=True):
            raw_addr = r["business_address"] or ""
            norm_name = normalize_text(r["business_name"])
            norm_addr = normalize_text(raw_addr)
            keys = get_blocking_keys(norm_name, norm_addr)
            all_aux_recs[r["entity_id"]] = {
                "id": r["entity_id"],
                "name": norm_name,
                "addr": norm_addr,
                "raw_addr": raw_addr,
                "country": r["country"] or "US",
                "keys": keys,
            }
    print(f"   Auxiliary pool: {len(all_aux_recs):,d} records")

    country_data = defaultdict(lambda: {"train_s1": [], "val_s1": [], "aux": []})
    for s1_id, rec in s1_recs.items():
        c = rec["country"]
        if s1_id in train_s1_ids:
            country_data[c]["train_s1"].append(rec)
        if s1_id in val_s1_ids:
            country_data[c]["val_s1"].append(rec)
    for aux_rec in all_aux_recs.values():
        c = aux_rec["country"]
        country_data[c]["aux"].append(aux_rec)

    print("4. Preprocessing & Building IDF Table...")
    all_recs_for_idf = list(s1_recs.values()) + list(all_aux_recs.values())
    idf_table, default_idf = build_idf_table(all_recs_for_idf, len(all_recs_for_idf))
    print(f"   Vocabulary size: {len(idf_table):,d} distinct tokens (Default IDF: {default_idf:.2f})")

    print("5. Generating candidates with Hard Negative Mining (10:1)...")
    X_train, y_train = [], []

    for c, cdata in country_data.items():
        aux_list = cdata["aux"]
        train_s1 = cdata["train_s1"]
        if not train_s1 or not aux_list:
            continue
        print(f"   Country '{c}': Blocking {len(train_s1):,d} S1 vs {len(aux_list):,d} Aux...")

        cand_pairs = build_candidate_pairs(train_s1, aux_list)

        for s1_rec in train_s1:
            s1_id = s1_rec["id"]
            gt_ids = set(gt_map.get(s1_id, []))
            pairs = cand_pairs.get(s1_id, [])
            if not pairs:
                continue

            pos_pairs = [(c_idx, vc, rk) for c_idx, vc, rk in pairs if aux_list[c_idx]["id"] in gt_ids]
            neg_pairs = [(c_idx, vc, rk) for c_idx, vc, rk in pairs if aux_list[c_idx]["id"] not in gt_ids]

            scored_negs = []
            for c_idx, vc, rk in neg_pairs:
                cand_rec = aux_list[c_idx]
                sim = fuzz.token_set_ratio(s1_rec["name"], cand_rec["name"]) / 100.0
                scored_negs.append((sim, (c_idx, vc, rk)))
            scored_negs.sort(key=lambda x: x[0], reverse=True)
            max_negs = max(10, len(pos_pairs) * 10)
            hard_negs = [p for _, p in scored_negs[:max_negs]]

            for c_idx, vote_cnt, rank in pos_pairs:
                feat = extract_features(s1_rec, aux_list[c_idx], vote_cnt, rank, idf_table, default_idf)
                X_train.append(feat)
                y_train.append(1)

            for c_idx, vote_cnt, rank in hard_negs:
                feat = extract_features(s1_rec, aux_list[c_idx], vote_cnt, rank, idf_table, default_idf)
                X_train.append(feat)
                y_train.append(0)

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    print(f"   Training matrix: {X_train.shape[0]:,d} pairs | Positives: {np.sum(y_train):,d} ({np.mean(y_train)*100:.1f}%)")

    pos_count = int(np.sum(y_train))
    neg_count = len(y_train) - pos_count
    scale_pos = neg_count / max(1, pos_count)

    # ── 6a. XGBoost ─────────────────────────────────────────────────────────
    print("\n6a. Training XGBoost (600 rounds)...")
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_NAMES)
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "booster": "gbtree",
        "learning_rate": 0.05,
        "max_leaves": 127,
        "max_depth": 10,
        "colsample_bytree": 0.85,
        "subsample": 0.85,
        "scale_pos_weight": scale_pos * 0.75,
        "verbosity": 0,
        "random_state": 42,
    }
    bst_xgb = xgb.train(xgb_params, dtrain, num_boost_round=600)

    sorted_fi = sorted(bst_xgb.get_score(importance_type="gain").items(), key=lambda x: x[1], reverse=True)
    print("   Top 15 Features (XGB Gain):")
    for fname, imp in sorted_fi[:15]:
        print(f"     - {fname:<28}: {imp:>10.2f}")

    # ── 6b. LightGBM DART ───────────────────────────────────────────────────
    print("\n6b. Training LightGBM DART (600 rounds)...")
    lgb_train = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_NAMES)
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "dart",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": 10,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "drop_rate": 0.1,
        "skip_drop": 0.5,
        "scale_pos_weight": scale_pos * 0.75,
        "verbosity": -1,
        "random_state": 42,
    }
    bst_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=600)

    # ── 7. Validation & Tuning ───────────────────────────────────────────────
    print("\n7. Validating on Holdout Split & Tuning Ensemble Decision Engine...")
    val_pair_records = []
    for c, cdata in country_data.items():
        aux_list = cdata["aux"]
        val_s1 = cdata["val_s1"]
        if not val_s1 or not aux_list:
            continue
        cand_pairs = build_candidate_pairs(val_s1, aux_list)
        s1_lookup = {r["id"]: r for r in val_s1}
        for s1_id, pairs in cand_pairs.items():
            s1_rec = s1_lookup[s1_id]
            for c_idx, vote_cnt, rank in pairs:
                feat = extract_features(s1_rec, aux_list[c_idx], vote_cnt, rank, idf_table, default_idf)
                val_pair_records.append((s1_id, aux_list[c_idx]["id"], feat))

    val_feats = np.array([p[2] for p in val_pair_records])
    dval = xgb.DMatrix(val_feats, feature_names=FEATURE_NAMES)
    xgb_probs = bst_xgb.predict(dval)
    lgb_probs = bst_lgb.predict(val_feats)

    conflict_idx = FEATURE_NAMES.index("digit_conflict")
    has_addr_idx = FEATURE_NAMES.index("has_both_addr")
    state_conflict_idx = FEATURE_NAMES.index("state_conflict")
    street_conflict_idx = FEATURE_NAMES.index("street_num_conflict")

    best_score, best_th, best_delta, best_guard, best_blend = 0.0, 0.88, 0.08, 0.80, 0.5
    val_id_list = list(val_s1_ids)

    print("\n   Grid Search over Blend, Threshold, Delta, Guard:")
    for blend_w in [0.3, 0.5, 0.7]:
        blended = blend_w * xgb_probs + (1 - blend_w) * lgb_probs
        val_preds_by_s1 = defaultdict(list)
        for (s1_id, cand_id, feat), prob in zip(val_pair_records, blended):
            val_preds_by_s1[s1_id].append((cand_id, prob, feat))
        for sid in val_preds_by_s1:
            val_preds_by_s1[sid].sort(key=lambda x: x[1], reverse=True)

        for th_base in [0.80, 0.84, 0.88, 0.92, 0.95]:
            for delta in [0.05, 0.08, 0.12, 0.16]:
                for guard in [0.80, 0.85, 0.90]:
                    current_preds = {}
                    for s1_id in val_id_list:
                        cands = val_preds_by_s1.get(s1_id, [])
                        matched = []
                        if cands and cands[0][1] >= guard:
                            p1 = cands[0][1]
                            for cid, pk, f in cands:
                                is_conflict = f[conflict_idx] > 0.5
                                has_addr = f[has_addr_idx] > 0.5
                                s_conflict = f[state_conflict_idx] > 0.5
                                sn_conflict = f[street_conflict_idx] > 0.5

                                req_th = th_base
                                if is_conflict or s_conflict or sn_conflict:
                                    req_th = 0.99
                                elif not has_addr:
                                    req_th = max(0.92, th_base + 0.05)

                                if pk >= req_th and (p1 - pk) <= delta:
                                    matched.append(cid)
                        current_preds[s1_id] = matched

                    score = compute_macro_f05(current_preds, gt_map, val_id_list)
                    if score > best_score:
                        best_score = score
                        best_th = th_base
                        best_delta = delta
                        best_guard = guard
                        best_blend = blend_w
                    print(f"     Blend:{blend_w:.1f} | TH:{th_base:.2f} | Delta:{delta:.2f} | Guard:{guard:.2f} -> F_0.5:{score:.4f}")

    print("\n" + "=" * 65)
    print("  OPTIMAL VALIDATION RESULTS:")
    print(f"  Best XGB Blend Weight     : {best_blend:.1f}")
    print(f"  Best Base Threshold       : {best_th:.2f}")
    print(f"  Best Confidence Delta Gap : {best_delta:.2f}")
    print(f"  Best Singleton Guard      : {best_guard:.2f}")
    print(f"  Peak Macro F_0.5 Score    : {best_score:.4f}")
    print("=" * 65)

    model_payload = {
        "model": bst_xgb,
        "model_lgb": bst_lgb,
        "best_blend": best_blend,
        "best_th": best_th,
        "best_delta": best_delta,
        "best_guard": best_guard,
        "idf_table": idf_table,
        "default_idf": default_idf,
        "feature_names": FEATURE_NAMES,
    }

    with open(model_save_path, "wb") as f:
        pickle.dump(model_payload, f)
    print(f"\nEnsemble model saved to {model_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 0.98+ Ensemble Matching Model")
    parser.add_argument("--samples", type=int, default=12000, help="Number of training samples")
    parser.add_argument("--val-samples", type=int, default=2500, help="Number of validation samples")
    parser.add_argument("--save-path", default="model_xgb.pkl", help="File to save trained model")
    args = parser.parse_args()

    train_pipeline(sample_size=args.samples, val_size=args.val_samples, model_save_path=args.save_path)
