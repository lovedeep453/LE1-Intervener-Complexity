import os
import pandas as pd
from conllu import parse_incr
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FOLDER = "data"
OUTPUT_FOLDER = "output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
rows = []

# Processing Each Language File 
for file in os.listdir(DATA_FOLDER):
    if not file.endswith(".conllu"):
        continue
    lang = file.split(".")[0]
    filepath = os.path.join(DATA_FOLDER, file)
    with open(filepath, "r", encoding="utf-8") as f:
        for sentence in parse_incr(f):
            # keep only normal tokens
            tokens = [t for t in sentence if isinstance(t["id"], int)]
            token_map = {t["id"]: t for t in tokens}
            # build child map for arity
            children = defaultdict(list)
            for t in tokens:
                head = t["head"]
                if head in token_map:
                    children[head].append(t["id"])
            # inspect each dependency
            for dep_token in tokens:
                head_id = dep_token["head"]
                if head_id == 0 or head_id not in token_map:
                    continue
                dep_id = dep_token["id"]
                left = min(head_id, dep_id)
                right = max(head_id, dep_id)
                # skip adjacent dependencies
                if right - left <= 1:
                    continue
                # words in between = interveners
                for i in range(left + 1, right):
                    if i not in token_map:
                        continue
                    node = token_map[i]
                    arity = len(children[i])
                    relation = "neither"
                    if node["head"] == head_id:
                        relation = "modifies_head"
                    elif node["head"] == dep_id:
                        relation = "modifies_dependent"
                    rows.append({
                        "language": lang,
                        "word": node["form"],
                        "upos": node["upostag"],
                        "arity": arity,
                        "relation": relation
                    })
                    
# Saving Data 
df = pd.DataFrame(rows)
csv_path = os.path.join(OUTPUT_FOLDER, "final_results.csv")
df.to_csv(csv_path, index=False)
print("Saved:", csv_path)
print(df.head())

# Graph 1 POS
plt.figure(figsize=(10,6))
sns.countplot(data=df, x="upos",
              order=df["upos"].value_counts().index)
plt.xticks(rotation=45)
plt.title("POS Distribution of Interveners")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "upos_distribution.png"))
plt.close()

# Graph 2 Arity
plt.figure(figsize=(8,5))
sns.histplot(df["arity"], bins=15)
plt.title("Arity Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "arity_distribution.png"))
plt.close()

# Graph 3 Relation 
plt.figure(figsize=(8,5))
sns.countplot(data=df, x="relation")
plt.title("Relation of Interveners")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "relation_distribution.png"))
plt.close()

# Graph 4 Language
plt.figure(figsize=(10,6))
sns.countplot(data=df, x="language",
              order=df["language"].value_counts().index)
plt.title("Interveners by Language")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "language_distribution.png"))
plt.close()

print("All graphs saved in output folder.")