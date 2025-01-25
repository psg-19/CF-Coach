import argparse

import joblib
import numpy as np
import pandas as pd

from style import GRID, INK, INK_SOFT, new_figure, save, shade
from train import build_features

STRETCH_LOW = 100
STRETCH_HIGH = 300

def tag_profile(problems, solved, level):
    band = problems[
        problems["rating"].between(level - 300, level + 100)
    ].copy()

    band["is_solved"] = [
        (c, i) in solved
        for c, i in zip(band["contest_id"], band["index"])
    ]

    exploded = (
        band.assign(
            tag=band["tags"].fillna("").str.split("|")
        )
        .explode("tag")
    )

    exploded = exploded[
        exploded["tag"].notna() &
        (exploded["tag"] != "")
    ]

    profile = exploded.groupby("tag").agg(
        in_band=("is_solved", "size"),
        solved=("is_solved", "sum"),
    )

    profile = profile[profile["in_band"] >= 25]
    profile["coverage"] = profile["solved"] / profile["in_band"]

    return profile.sort_values("coverage")


def chart_tag_profile(profile, overall_coverage, handle):
    shown = profile.sort_values("coverage", ascending=False)

    figure, axes = new_figure(
        9,
        8,
        f"Topic coverage for {handle}",
        "Share of problems at your level solved, per topic",
    )

    percentages = (shown["coverage"] * 100).tolist()

    bars = axes.barh(
        shown.index,
        percentages,
        color=shade(percentages),
        height=0.72
    )

    axes.bar_label(
        bars,
        fmt="%.0f%%",
        padding=6,
        color=INK,
        fontsize=9
    )

    axes.axvline(
        overall_coverage * 100,
        color=INK_SOFT,
        linewidth=1.5,
        linestyle="--"
    )

    axes.annotate(
        f"your average {overall_coverage * 100:.0f}%",
        xy=(overall_coverage * 100, len(shown) - 0.4),
        xytext=(6, 0),
        textcoords="offset points",
        color=INK_SOFT,
        fontsize=9,
        va="center"
    )

    axes.set_xlabel(
        "Problems solved at your level (%)",
        color=INK_SOFT,
        fontsize=10
    )

    axes.set_xlim(
        0,
        max(max(percentages), overall_coverage * 100) * 1.25
    )

    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)

    save(figure, "07_your_tag_profile.png")
