import json
import os
from collections import Counter

base_dir = "./added_non_annotation_results/"
annotator_files = [os.path.join(base_dir, f"annotator_part1_{i}_fixed.json") for i in range(5)]


annotators = []
for path in annotator_files:
    with open(path, "r", encoding="utf-8") as f:
        annotators.append(json.load(f))

wrong_buckets = {3: [], 4: [], 5: []}

for idx, items in enumerate(zip(*annotators)):

    cats = [ann["category"] for ann in items]
    preds = [ann["predict"] for ann in items]


    if any("non_" in cat for cat in cats):
        wrong_count = sum(p == 1 for p in preds)
        if wrong_count >= 3:
            record = {
                "index": idx,
                "category": cats[0],   # 다 같다고 가정
                "text": items[0]["text"],  # 다 같다고 가정
                # "predicted": preds,
                "subset_label": f"{wrong_count}/5"
            }
            wrong_buckets[wrong_count].append(record)

for k, v in wrong_buckets.items():
    if not v:
        continue
    out_path = os.path.join(base_dir, f"non_category_wrong_{k}of5.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_path} with {len(v)} records")

for k, v in wrong_buckets.items():
    counter = Counter(item["category"] for item in v)
    print(f"\n== {k}/5 Wrong (non_* only) ==")
    for cat, cnt in counter.items():
        print(f"{cat}: {cnt}")

import json
import os
import pandas as pd
from collections import defaultdict

base_dir = "./added_non_annotation_results/"
json_files = [
    os.path.join(base_dir, f"non_category_wrong_{k}of5.json")
    for k in (3, 4, 5)
]

category_buckets = defaultdict(list)

for path in json_files:
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found")
        continue

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for idx, item in enumerate(data):
        row = {
            "id": idx,  # index 기반 ID
            "text": item.get("text", ""),
            "label": item.get("label", ""),
            "category": item.get("category", ""),
            "predicted": 1,  # 무조건 1로 통일
            "subset_label": item.get("subset_label", ""),
            "intent_check": 1
        }
        category_buckets[item.get("category", "unknown")].append(row)

for cat, rows in category_buckets.items():
    safe_cat = cat.replace("/", "_").replace(" ", "_")
    out_path = os.path.join(base_dir, f"{safe_cat}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"✔ Saved {out_path} with {len(df)} rows")
