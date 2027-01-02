"""Draw the teaching diagrams and recompute the worked examples."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, save, plt, BLUE, RED, CYAN, GRAY, GREEN

setup()


def diagram(name, nodes, edges, height=3):
    fig, ax = plt.subplots(figsize=(10, height))
    ax.set(xlim=(0, 10), ylim=(0, height))
    ax.axis("off")
    boxes = []
    for x, y, w, label, color in nodes:
        h = 0.42 + 0.22 * label.count("\n")
        box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                             boxstyle="round,pad=0.04,rounding_size=0.08",
                             facecolor=color + "0D", edgecolor=color, lw=1.4)
        ax.add_patch(box)
        ax.text(x, y, label, color=BLUE, ha="center", va="center",
                fontsize=11, linespacing=1.35)
        boxes.append(box)
    for i, j, curve in edges:
        arrow = FancyArrowPatch(nodes[i][:2], nodes[j][:2], patchA=boxes[i],
                                patchB=boxes[j], mutation_scale=14, lw=1.4,
                                arrowstyle="-|>", color=GRAY, shrinkA=2, shrinkB=3,
                                connectionstyle=f"arc3,rad={curve}")
        ax.add_patch(arrow)
    save(fig, TOPIC, name)


# Pass the pinned cumulative.csv file as the sole argument.
TOPIC = "sklearn-api-coding-agents"
path = Path(sys.argv[1])
digest = "b77f7332b7fe9fbc5ce4650b7d9f7aea035082ddd2b5701039eaadad2396db65"
assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
table = pd.read_csv(path, low_memory=False)
label = table["koi_disposition"]
mask = label.isin(["CONFIRMED", "FALSE POSITIVE"])
fields = [
    "koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq",
    "koi_insol", "koi_model_snr", "koi_steff", "koi_srad"
]
X = table.loc[mask, fields]
y = label[mask].eq("CONFIRMED").astype(int)
xt, xs, yt, ys = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(X.shape, y.mean(), X.isna().sum().to_list(), xt.shape, xs.shape)
print("majority", ys.eq(yt.mode().iloc[0]).mean())
predictions = []
for estimator in [LogisticRegression(max_iter=1000), KNeighborsClassifier(n_neighbors=9)]:
    pipeline = Pipeline([("fill", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()), ("model", estimator)])
    pipeline.fit(xt, yt)
    pred = pipeline.predict(xs)
    predictions.append(pred)
    print(type(estimator).__name__, np.sum(pred == ys), pipeline.score(xs, ys))
print("disagreements", np.count_nonzero(predictions[0] != predictions[1]))

diagram("interfaces", [
    (1.15, 2.25, 1.9, "Training rows", BLUE),
    (4.6, 2.25, 3.3, "Impute and scale\nfit, then transform", CYAN),
    (8.3, 2.25, 2.9, "Classifier\nfit with labels", BLUE),
    (1.15, 0.75, 1.9, "Test rows", BLUE),
    (4.6, 0.75, 3.3, "Impute and scale\ntransform only", CYAN),
    (8.3, 0.75, 2.9, "Same classifier\npredict", GREEN)
], [(0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0), (1, 4, 0), (2, 5, 0)])

diagram("loop", [
    (1.45, 2.3, 2.4, "Read scope", BLUE),
    (5, 2.3, 2.7, "Propose edit", CYAN),
    (8.55, 2.3, 2.4, "Run checks", BLUE),
    (8.55, 0.7, 2.4, "Inspect result", BLUE),
    (5, 0.7, 2.7, "Failure in scope", RED),
    (1.45, 0.7, 2.4, "Human review", GREEN)
], [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 1, 0),
    (3, 5, -0.16)], height=3.0)

diagram("workflow", [
    (1.25, 2.25, 2.1, "Specify order", BLUE),
    (5, 2.25, 3.4, "Request a test first", CYAN),
    (8.55, 2.25, 2.65, "Observe reversal", RED),
    (8.55, 0.75, 2.65, "Repair selection", CYAN),
    (5, 0.75, 3.4, "Check values and shape", BLUE),
    (1.25, 0.75, 2.1, "Disclose", GREEN),
], [(i, i + 1, 0) for i in range(5)])

diagram("responsibility", [
    (1.6, 2.3, 2.8, "Assistant proposes", CYAN),
    (5, 2.3, 2.8, "Patch and tests", CYAN),
    (8.4, 2.3, 2.8, "Reported checks", CYAN),
    (1.6, 0.7, 2.8, "Student specifies", BLUE),
    (5, 0.7, 2.8, "Inspect and rerun", BLUE),
    (8.4, 0.7, 2.8, "Decide and disclose", GREEN),
], [(0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0), (1, 4, 0), (2, 5, 0)])
