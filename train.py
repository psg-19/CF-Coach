from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from style import BLUE, GRID, INK, INK_SOFT, SURFACE, new_figure, save, shade

NUMERIC_FEATURES = ["index_num", "points", "n_tags", "year"]


def build_features(problems, tag_vocabulary=None, columns=None):
    features = problems[NUMERIC_FEATURES].copy()

    divisions = pd.get_dummies(problems["division"], prefix="div")
    features = pd.concat([features, divisions], axis=1)

    tag_lists = problems["tags"].fillna("").str.split("|")

    if tag_vocabulary is None:
        tag_vocabulary = sorted(
            {tag for tags in tag_lists for tag in tags if tag}
        )

    for tag in tag_vocabulary:
        features[f"tag_{tag}"] = tag_lists.apply(
            lambda tags: int(tag in tags)
        )

    if columns is not None:
        features = features.reindex(
            columns=columns,
            fill_value=0
        )

    return features, tag_vocabulary


def split_by_time(problems):
    ordered = problems.sort_values("contest_id").reset_index(drop=True)
    cutoff = int(len(ordered) * 0.8)

    return (
        ordered.iloc[:cutoff],
        ordered.iloc[cutoff:]
    )


def report(name, actual, predicted, results):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        f"  {name:<28} "
        f"MAE {mae:7.1f}   "
        f"RMSE {rmse:7.1f}   "
        f"R2 {r2:6.3f}"
    )

    return mae


def chart_feature_importance(model, feature_names):
    gain = pd.Series(
        model.booster_.feature_importance(
            importance_type="gain"
        ),
        index=feature_names,
    )

    share = (
        gain / gain.sum() * 100
    ).sort_values().tail(18)

    figure, axes = new_figure(
        9,
        7,
        "What the model uses to judge difficulty",
        "Share of the model's total error reduction, per feature",
    )

    bars = axes.barh(
        share.index,
        share.values,
        color=shade(share.values.tolist()),
        height=0.72
    )

    axes.bar_label(
        bars,
        fmt="%.1f%%",
        padding=6,
        color=INK,
        fontsize=9
    )

    axes.set_xlabel(
        "Share of total gain (%)",
        color=INK_SOFT,
        fontsize=10
    )

    axes.set_xlim(
        0,
        share.values.max() * 1.15
    )

    axes.grid(
        axis="x",
        color=GRID,
        linewidth=1
    )

    axes.set_axisbelow(True)

    save(
        figure,
        "05_feature_importance.png"
    )


def chart_predicted_vs_actual(actual, predicted):
    figure, axes = new_figure(
        7,
        7,
        "Predicted vs actual difficulty",
        "Each dot is one problem from the held-out test set",
    )

    axes.scatter(
        actual,
        predicted,
        s=9,
        alpha=0.25,
        color=BLUE,
        edgecolors="none"
    )

    limits = [700, 3600]

    axes.plot(
        limits,
        limits,
        color=INK_SOFT,
        linewidth=1.5,
        linestyle="--"
    )

    axes.annotate(
        "perfect prediction",
        xy=(3100, 3100),
        xytext=(0, 10),
        textcoords="offset points",
        color=INK_SOFT,
        fontsize=9,
        rotation=45,
        ha="center"
    )

    axes.set_xlim(limits)
    axes.set_ylim(limits)

    axes.set_xlabel(
        "Actual rating",
        color=INK_SOFT,
        fontsize=10
    )

    axes.set_ylabel(
        "Predicted rating",
        color=INK_SOFT,
        fontsize=10
    )

    axes.grid(
        color=GRID,
        linewidth=1
    )

    axes.set_axisbelow(True)

    save(
        figure,
        "06_predicted_vs_actual.png"
    )

