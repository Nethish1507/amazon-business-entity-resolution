"""
ML Challenge 2026 - Exploratory Data Analysis (EDA) Script
Analyzes dataset sizes, country distributions, ground truth match patterns,
singleton ratios, and prints real-world matched examples.
"""

import os
import polars as pl

DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

def print_separator(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def main():
    print_separator("1. INSPECTING DATASET ROW COUNTS & SCHEMA")

    # Fast row counting using polars scan or read
    files = {
        "train_source1": os.path.join(TRAIN_DIR, "train_source1.tsv"),
        "train_source2": os.path.join(TRAIN_DIR, "train_source2.tsv"),
        "train_source3": os.path.join(TRAIN_DIR, "train_source3.tsv"),
        "train_ground_truth": os.path.join(TRAIN_DIR, "train_ground_truth.tsv"),
        "test_source1": os.path.join(TEST_DIR, "test_source1.tsv"),
        "test_source2": os.path.join(TEST_DIR, "test_source2.tsv"),
        "test_source3": os.path.join(TEST_DIR, "test_source3.tsv"),
    }

    for name, path in files.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            # Scan only entity_id to quickly get count
            df_lazy = pl.scan_csv(path, separator="\t", has_header=True, infer_schema_length=0)
            count = df_lazy.select(pl.len()).collect().item()
            print(f"{name:<20}: {count:>10,d} rows  ({size_mb:6.1f} MB)")

    print_separator("2. COUNTRY DISTRIBUTION")
    for name, path in [("train_source1", files["train_source1"]), ("test_source1", files["test_source1"])]:
        if os.path.exists(path):
            df = pl.read_csv(path, separator="\t", columns=["country"])
            print(f"\nCountry counts in {name}:")
            counts = df["country"].value_counts().sort("count", descending=True)
            for row in counts.iter_rows(named=True):
                print(f"  {row['country']}: {row['count']:,d} ({row['count']/len(df)*100:.2f}%)")

    print_separator("3. GROUND TRUTH & SINGLETON ANALYSIS")
    gt_df = pl.read_csv(files["train_ground_truth"], separator="\t")
    total_gt_entities = len(gt_df)

    # Check nulls / empty string matches
    empty_matches = gt_df.filter(pl.col("matched_entity_ids").is_null() | (pl.col("matched_entity_ids") == ""))
    num_singletons = len(empty_matches)
    num_matched = total_gt_entities - num_singletons

    print(f"Total Source 1 entities in Ground Truth: {total_gt_entities:,d}")
    print(f"Singletons (0 matches)                : {num_singletons:,d} ({num_singletons/total_gt_entities*100:.2f}%)")
    print(f"Entities with matches                 : {num_matched:,d} ({num_matched/total_gt_entities*100:.2f}%)")

    # Match count distribution
    matched_df = gt_df.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
    match_lengths = [len(m.split(",")) for m in matched_df["matched_entity_ids"]]

    s2_count = sum(m.count("S2-") for m in matched_df["matched_entity_ids"])
    s3_count = sum(m.count("S3-") for m in matched_df["matched_entity_ids"])

    print(f"\nTotal match links: {sum(match_lengths):,d}")
    print(f"  Matches to Source 2: {s2_count:,d} ({s2_count/sum(match_lengths)*100:.2f}%)")
    print(f"  Matches to Source 3: {s3_count:,d} ({s3_count/sum(match_lengths)*100:.2f}%)")
    print(f"Average matches per non-singleton entity: {sum(match_lengths)/len(match_lengths):.2f}")
    print(f"Max matches for a single entity         : {max(match_lengths) if match_lengths else 0}")

    print_separator("4. REAL EXAMPLES OF MATCHED ENTITIES (NOISE PATTERNS)")
    # Sample 3 non-singleton entities
    sample_gt = matched_df.head(3)
    sample_s1_ids = sample_gt["source1_entity_id"].to_list()

    s1_records = pl.read_csv(files["train_source1"], separator="\t").filter(pl.col("entity_id").is_in(sample_s1_ids))
    s1_map = {r["entity_id"]: r for r in s1_records.iter_rows(named=True)}

    # Gather target IDs
    all_target_ids = []
    for r in sample_gt.iter_rows(named=True):
        all_target_ids.extend(r["matched_entity_ids"].split(","))

    s2_ids = [i for i in all_target_ids if i.startswith("S2-")]
    s3_ids = [i for i in all_target_ids if i.startswith("S3-")]

    s2_records = pl.read_csv(files["train_source2"], separator="\t").filter(pl.col("entity_id").is_in(s2_ids))
    s3_records = pl.read_csv(files["train_source3"], separator="\t").filter(pl.col("entity_id").is_in(s3_ids))

    cand_map = {r["entity_id"]: r for r in s2_records.iter_rows(named=True)}
    cand_map.update({r["entity_id"]: r for r in s3_records.iter_rows(named=True)})

    for r in sample_gt.iter_rows(named=True):
        s1_id = r["source1_entity_id"]
        s1_rec = s1_map.get(s1_id, {})
        targets = r["matched_entity_ids"].split(",")
        s1_name = str(s1_rec.get('business_name', '')).encode('ascii', errors='replace').decode('ascii')
        s1_addr = str(s1_rec.get('business_address', '')).encode('ascii', errors='replace').decode('ascii')
        print(f"\n[REFERENCE S1] ID: {s1_id} | Country: {s1_rec.get('country')}")
        print(f"   Name   : {s1_name}")
        print(f"   Address: {s1_addr}")
        print("   --- MATCHES ---")
        for tid in targets[:3]:
            cand = cand_map.get(tid, {})
            c_name = str(cand.get('business_name', '')).encode('ascii', errors='replace').decode('ascii')
            c_addr = str(cand.get('business_address', '')).encode('ascii', errors='replace').decode('ascii')
            print(f"   -> [{tid[:2]}] ID: {tid} | Country: {cand.get('country')}")
            print(f"      Name   : {c_name}")
            print(f"      Address: {c_addr}")

if __name__ == "__main__":
    main()