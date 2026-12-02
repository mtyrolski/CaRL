"""Plot the measured train contrasts and earlier generator validation pairs."""

import csv
import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SOURCE = Path("analysis/icl/offline_pilot/craftax_luna/campaign_restart/scoped_feedback/final_contract_scale_coverage")
LOW, HIGH = "#14646b", "#9d3e21"
QUIET, CONTACT = "#a3afb5", "#72658c"


def rows(filename):
    with (SOURCE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_pair(axis, y, low, high, *, contact):
    axis.hlines(y, low, high, color=CONTACT if contact else QUIET, linewidth=1.5)
    axis.scatter(low, y, color=LOW, marker="o", zorder=3, s=34)
    axis.scatter(high, y, color=HIGH, marker="D", zorder=3, s=31)


def build():
    plt.switch_backend("Agg")
    floors = rows("stage_coverage.csv")
    training = [row for row in rows("train_pools.csv") if row["rank_status"] == "usable_low_high"]
    development = rows("development.csv")
    if len(training) != sum(int(row["train_pairs"]) for row in floors) or len(development) != sum(
            int(row["exact_pi_development_generator_pairs"]) for row in floors):
        raise ValueError("The plotted pairs differ from audited coverage")
    matplotlib.rcParams.update({"svg.hashsalt": "carl-craftax-rank-coverage", "font.family": "DejaVu Sans"})
    figure, (train, dev) = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=(1.9, 1))
    stage_midpoints, stage_names = [], []
    start = 0
    for floor in floors:
        block = sorted((row for row in training if row["floor"] == floor["floor"]),
                       key=lambda row: (row["contact"], int(row["tick"]), row["id"]))
        if not block:
            continue
        middle = start + (len(block) - 1) / 2
        stage_midpoints.append(middle)
        stage_names.append(f"{floor['stage']} ({len(block)})")
        for offset, row in enumerate(block):
            low, high = json.loads(row["pair"])
            if not (low["u"] <= .35 and high["u"] >= .65 and high["d"] - low["d"] >= 3):
                raise ValueError("An example pair falls outside its declared support")
            draw_pair(train, start + offset, low["d"], high["d"], contact=row["contact"] != "quiet_view")
        start += len(block) + .6
    train.set(ylim=(start, -1), yticks=stage_midpoints, yticklabels=stage_names,
              title=f"Train rank examples\n{len(training)} eligible paired pools")

    labels = []
    for number, row in enumerate(development):
        low, high = sorted(json.loads(row["arms"]), key=lambda item: item["u"])
        short, long = low["hit"][0], high["hit"][0]
        if (low["u"], high["u"]) != (.25, .75) or long - short != int(row["high_minus_low"]):
            raise ValueError("Development chart needs the matched requested scale and observed first hits")
        draw_pair(dev, number, short, long, contact=False)
        dev.annotate(f"+{long - short}", (long, number), xytext=(6, 0), textcoords="offset points", va="center")
        labels.append(floors[int(row["floor"])]["stage"])
    dev.set(ylim=(len(labels) + .45, -.65), yticks=range(len(labels)), yticklabels=labels,
            title=f"Generator validation\nEarlier bank · {len(development)} starts")

    for axis in (train, dev):
        axis.set(xlim=(0, 41))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e4e9ec", linewidth=.7)
        axis.tick_params(axis="both", length=0)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#cdd5d9")
    legend = [
        Line2D([], [], linestyle="", marker="o", color=LOW, label="Lower rank or requested scale"),
        Line2D([], [], linestyle="", marker="D", color=HIGH, label="Higher rank or requested scale"),
        Line2D([], [], color=CONTACT, label="Visible contact in the train view"),
    ]
    figure.legend(handles=legend, loc="lower center", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, .038))
    figure.subplots_adjust(left=.18, right=.98, bottom=.22, top=.88, wspace=.50)
    figure.supxlabel("Controllable actions to first preserving hit", y=.115, size=11)
    figure.text(.5, .03, "Train dots show means among successes. The earlier held test used the smaller example bank.",
                ha="center", color="#3e4e56", size=9)
    for extension in ("svg", "png"):
        figure.savefig(SOURCE / f"rank-duration-coverage.{extension}", dpi=190,
                       metadata={"Date": None} if extension == "svg" else {})
    plt.close(figure)


if __name__ == "__main__":
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        raise ValueError("Build the figure from saved data with zero model budget")
    build()
