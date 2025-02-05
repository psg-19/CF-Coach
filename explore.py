import pandas as pd

from style import BLUE, GRID, INK, INK_SOFT, SURFACE, new_figure, save, shade

def chart_rating_distribution(problems):
    figure, axes = new_figure(
        9, 5,
        "Most Codeforces problems sit between 800 and 2000",
        f"Difficulty rating of {len(problems):,} rated problems",
    )
    axes.hist(
        problems["rating"],
        bins=range(800, 3600, 100),
        color=BLUE,
        edgecolor=SURFACE,
        linewidth=1
    )
    axes.set_xlabel("Difficulty rating", color=INK_SOFT, fontsize=10)
    axes.set_ylabel("Number of problems", color=INK_SOFT, fontsize=10)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    save(figure, "01_rating_distribution.png")

