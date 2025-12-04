# VP_decoder/challenging/case_i 중에 포함되지 않는 데이터를 sms_full.csv에서 분리하여 Train Test Split
# Model은 3번 index 사용 (google-bert/bert-base-multilingual-cased) PEFT LoRA

import os
import pandas as pd

sms_full = pd.read_csv("./sms_full.csv")
# case_path = "./../../VP_decoder/challenging"

challengingtest_path = "./challengingtest"

artifact_file_path = challengingtest_path+"/artifact.csv"
tfidf_file_path = challengingtest_path+"/tfidf.csv"

artifact_df = pd.read_csv(artifact_file_path)
tfidf_df = pd.read_csv(tfidf_file_path)

artifact = sms_full.loc[~sms_full["text"].isin(artifact_df["text"])]
tfidf = sms_full.loc[~sms_full["text"].isin(tfidf_df["text"])]

artifact.to_csv("./artifact_train.csv", index=False, encoding="utf-8-sig")
tfidf.to_csv("./tfidf_train.csv", index=False, encoding="utf-8-sig")
print(f"artifact: test={len(artifact_df)}, train={len(artifact)}")
print(f"tfidf: test={len(tfidf_df)}, train={len(tfidf)}")
