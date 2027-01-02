"""Draw the teaching diagrams and recompute the worked examples."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from matplotlib.dates import DateFormatter, DayLocator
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


# Arguments in order: AirQualityUCI.csv and cumulative.csv.
TOPIC = "pandas-timeseries-scipy"
air_path, space_path = map(Path, sys.argv[1:])
air_digest = "ecd688a6683bc855232049159439544da0450707f91a4f28907389428acdeba1"
space_digest = "b77f7332b7fe9fbc5ce4650b7d9f7aea035082ddd2b5701039eaadad2396db65"
assert hashlib.sha256(air_path.read_bytes()).hexdigest() == air_digest
assert hashlib.sha256(space_path.read_bytes()).hexdigest() == space_digest

raw = pd.read_csv(air_path, encoding="utf-8-sig")
table = raw.dropna(how="all").dropna(axis=1, how="all")
stamp = pd.to_datetime(table.Date + " " + table.Time, format="%m/%d/%Y %H:%M:%S")
raw_co = table.set_index(stamp)["CO(GT)"]
co = raw_co.replace(-200, np.nan)
daily = co.resample("D").mean()
smooth = co.rolling("24h", min_periods=12).mean()
print(raw.shape, table.shape, stamp.min(), stamp.max(), co.isna().sum())
print(raw_co.mean(), co.mean(), len(daily), daily.count(), daily.mean())
print(co.groupby(co.index.hour).agg(["count", "mean"]).loc[[5, 19]])
print(co.iloc[:2], co.iloc[:6].mean(), co.loc["2004-03"].size)
print(smooth.iloc[23], smooth.count(), co.rolling("24h", min_periods=24).mean().count())

fig, axes = plt.subplots(1, 2, figsize=(9.3, 2.7), layout="constrained")
for ax, values, title, colour in zip(
    axes, [raw_co, co], ["Codes left in", "Codes masked"], [RED, BLUE]
):
    ax.plot(values.iloc[:72], color=colour, lw=1.35, marker=".", ms=3)
    ax.set(title=title, ylabel="CO (mg/m$^3$)")
    ax.xaxis.set_major_locator(DayLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%d Mar"))
    ax.grid(axis="y", alpha=0.2)
axes[0].annotate("Missing code", xy=(stamp.iloc[10], -200),
                 xytext=(stamp.iloc[22], -120), ha="center", fontsize=8,
                 arrowprops={"arrowstyle": "->"})
save(fig, TOPIC, "sentinel")

fig, ax = plt.subplots(figsize=(9, 2.9), layout="constrained")
span = slice("2004-03-11", "2004-03-18")
ax.plot(co.loc[span], color=CYAN, label="Hourly", lw=1.1)
ax.plot(smooth.loc[span], color=BLUE, label="Trailing 24 hours")
ax.scatter(daily.loc[span].index + pd.Timedelta(hours=12), daily.loc[span],
           color=RED, zorder=3, s=28, label="Daily mean at noon")
ax.set(ylabel="CO (mg/m$^3$)", xlabel="March 2004")
ax.xaxis.set_major_formatter(DateFormatter("%d %b"))
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, TOPIC, "windows")

diagram("artists", [
    (1.4, 1.5, 2.3, "Figure", BLUE),
    (4.7, 2.3, 2.6, "Upper Axes", CYAN),
    (4.7, 0.7, 2.6, "Lower Axes", CYAN),
    (8.4, 2.3, 2.9, "Line2D and legend", GREEN),
    (8.4, 0.7, 2.9, "Bars and annotation", GREEN),
], [(0, 1, 0), (0, 2, 0), (1, 3, 0), (2, 4, 0)])


def duration(days, a, b):
    return a * days ** b


stars = pd.read_csv(space_path, low_memory=False)
subset = stars[stars.koi_disposition.eq("CONFIRMED") & stars.koi_srad.between(.8, 1.2)]
x, y = subset.koi_period.to_numpy(), subset.koi_duration.to_numpy()
params, cov = curve_fit(duration, x, y, p0=(1, 1 / 3))
se = np.sqrt(cov[1, 1])
print(len(x), params, se, (params[1] - 1 / 3) / se)
grid = np.geomspace(x.min(), x.max(), 250)
fig, ax = plt.subplots(figsize=(8.7, 3.1), layout="constrained")
ax.scatter(x, y, color=CYAN, s=9, alpha=0.36, edgecolors="none", label="Confirmed")
ax.plot(grid, duration(grid, *params), color=BLUE, label="Fit in hours")
ax.plot(grid, duration(grid, params[0], 1 / 3), color=RED, ls="--",
        label="One third, same amplitude")
ax.set(xscale="log", yscale="log", xlabel="Period (days)", ylabel="Duration (hours)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.19))
save(fig, TOPIC, "transit")
