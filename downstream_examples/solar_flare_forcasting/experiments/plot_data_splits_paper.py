"""Paper version of plot_data_splits.py, drawn at the ICML page width (6.75 in).

Top: total hours per split. Below: hours per month for the three splits on one 2010-2024 timeline.
Colour shows the split; orange bars are flare hours in every split. leaky_validation is left out because it is not used,
so every month belongs to one split.

Usage (from downstream_examples/solar_flare_forcasting):
    python experiments/plot_data_splits_paper.py
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

SPLITS = {
    "train": "assets_224/train.csv",
    "validation": "assets_224/validation.csv",
    "test": "assets_224/test.csv",
}
COLORS = {"train": "#257de0", "validation": "#8e24aa", "test": "#00b894"}
FLARE_COLOR = "#eb6834"
LABEL = "label_max"
OUT = "experiments/data_splits_paper"

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlepad": 4, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})

data = {name: pd.read_csv(path, parse_dates=["timestamp"]) for name, path in SPLITS.items()}
names = list(data)

fig = plt.figure(figsize=(6.75, 3.8))
top, bottom = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.44, left=0.085, right=0.99, top=0.948, bottom=0.104)

# --- Total hours per split ---
ax = fig.add_subplot(top)
width = 0.38
for i, (name, df) in enumerate(data.items()):
    n_flare = int(df[LABEL].sum())
    for shift, count, color in ((-width / 2, len(df) - n_flare, COLORS[name]), (width / 2, n_flare, FLARE_COLOR)):
        ax.bar(i + shift, count, width, color=color)
        ax.annotate(f"{count:,}\n({100 * count / len(df):.1f}%)", (i + shift, count), ha="center", va="bottom",
                    fontsize=7, xytext=(0, 2), textcoords="offset points")
ax.set_xticks(range(len(names)), names)
ax.set_ylim(0, 84000)
ax.set_yticks([0, 20000, 40000, 60000], ["0", "20k", "40k", "60k"])
ax.set_ylabel("hours")
ax.set_title("total hours per split", loc="left")

# --- Hours per month, all splits on one timeline ---
ax = fig.add_subplot(bottom)
months = pd.date_range("2010-05-01", "2024-12-01", freq="MS")
height = pd.Series(0, index=months)   # how tall each month's stack is so far
for name in names:
    monthly = data[name].set_index("timestamp")[LABEL].resample("MS").agg(["sum", "count"]).reindex(months, fill_value=0)
    assert not (height[monthly["count"] > 0] > 0).any(), "a month belongs to two splits"
    for hours, color in ((monthly["count"] - monthly["sum"], COLORS[name]), (monthly["sum"], FLARE_COLOR)):
        some = hours > 0   # PDF viewers draw zero-height bars as thin lines, so leave them out
        ax.bar(months[some], hours[some], width=25, align="edge", bottom=height[some], color=color)
        height += hours
assert height.sum() == sum(len(df) for df in data.values())
ax.set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2025-01-31"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylim(0, 780)
ax.set_yticks([0, 250, 500, 750])
ax.set_xlabel("year")
ax.set_ylabel("hours")
ax.set_title("hours per month", loc="left")
ax.grid(axis="y", alpha=0.3, linewidth=0.5)
ax.legend(handles=[Patch(color=COLORS[name], label=name) for name in names] + [Patch(color=FLARE_COLOR, label="flare (any split)")],
          loc="lower right", bbox_to_anchor=(1, 0.995), ncol=4, frameon=False, borderaxespad=0,
          handlelength=1.1, handleheight=0.8, handletextpad=0.5, columnspacing=1.3)

for ax in fig.axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
fig.align_ylabels(fig.axes)

for extension in ("pdf", "png"):
    fig.savefig(f"{OUT}.{extension}", dpi=300)
print({name: (len(df), int(df[LABEL].sum())) for name, df in data.items()})
print(f"saved {OUT}.pdf and {OUT}.png")
