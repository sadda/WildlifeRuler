import argparse
import ast
import os
import pickle

import cv2
import lmdb
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from wildlife_datasets.datasets import utils

from wildlife_ruler.cache import decode_mask
from wildlife_ruler.carapace import get_back_curve
from wildlife_ruler.centerline import connect_parts, get_centerline, longest_distance_one_mask, longest_distance_two_masks
from wildlife_ruler.ruler import LaserPoints, RulerNetGrid

root_turtles = "/data/wildlife_datasets/data/TurtlesOfSMSRC"
root_fish = "/data/wildlife_datasets/ruler/BarraRulerDataset"
root_seahorses = "/data/wildlife_datasets/ruler/seahorse"
root_newts = "/data/wildlife_datasets/newts_kent"
root_masks = "/data/wildlife_datasets/ruler/masks"
root_results = "/data/wildlife_datasets/ruler/results"
root_figures = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
path_turtle_matches = "/home/sadda/Projects/turtle_re_id/scripts/SMSRC/hidden/matched_encounters.txt"

color_main = "#257de0"
color_other = "#a3a3a3"
color_median = "#191919"
color_mask = (230, 30, 30)
color_scale = "#0050ff"


def load(name: str, ruler: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(root_results, f"{name}.csv"))
    df["length"] = df[f"length_{ruler}"]
    return df


def load_fish() -> pd.DataFrame:
    return load("fish", "grid")


def load_seahorses() -> pd.DataFrame:
    return load("seahorses", "grid")


def load_newts() -> pd.DataFrame:
    df = load("newts", "grid")
    df["individual"] = df["identity"]
    df["week"] = df["path"].str.extract(r"/Week (-?\d+)", expand=False).astype(float)
    df["session"] = df["year"].astype(str) + "/" + df["week"].astype(str)
    return df


def load_turtles() -> pd.DataFrame:
    df = load("turtles", "laser")
    with open(path_turtle_matches) as file:
        matches = ast.literal_eval(file.read())
    graph = nx.Graph()
    graph.add_nodes_from(df["encounter_id"])
    for match in matches:
        nx.add_path(graph, match)
    individuals = {}
    for i, encounters in enumerate(nx.connected_components(graph)):
        for encounter in encounters:
            individuals[encounter] = i
    df["individual"] = df["encounter_id"].map(individuals)
    df["session"] = df["encounter_id"]
    df["year"] = df["date"].str[:4].astype(int)
    return df


def load_row(name: str, path_end: str) -> pd.Series:
    df = pd.read_csv(os.path.join(root_results, f"{name}.csv"))
    return df[df["path"].str.endswith(path_end)].iloc[0]


def load_masks(name: str, image_id: str) -> np.ndarray:
    env = lmdb.open(os.path.join(root_masks, name), readonly=True, lock=False)
    with env.begin() as transaction:
        value = transaction.get(image_id.encode())
    env.close()
    return decode_mask(pickle.loads(bytes(value)))


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def plot_histogram(ax: plt.Axes, lengths: pd.Series, limits: tuple[float, float], xlabel: str) -> None:
    lengths = lengths.dropna()
    n_outside = (~lengths.between(*limits)).sum()
    ax.hist(lengths, bins=40, range=limits, color=color_main, edgecolor="white")
    ax.axvline(lengths.median(), color=color_median, linewidth=2, label=f"median {lengths.median():.1f} cm")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Photos")
    ax.set_title(f"{len(lengths)} photos, {n_outside} outside the axis", loc="left", fontsize=11)
    ax.legend(frameon=False)
    clean_axis(ax)


def plot_agreement(ax: plt.Axes, x: pd.Series, y: pd.Series, limits: tuple[float, float], xlabel: str, ylabel: str) -> None:
    ax.plot(limits, limits, color="#666666", linewidth=1.2, linestyle="--", label="equal")
    ax.scatter(x, y, s=30, color=color_main, edgecolor="white", linewidth=0.6, zorder=2)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="upper left")
    clean_axis(ax)


def get_differences(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    same = []
    different = []
    for _, df_year in df.dropna(subset="length").groupby("year"):
        rows, cols = np.triu_indices(len(df_year), k=1)
        length = df_year["length"].to_numpy()
        individual = df_year["individual"].to_numpy()
        session = df_year["session"].to_numpy()
        difference = 200 * np.abs(length[rows] - length[cols]) / (length[rows] + length[cols])
        is_same = individual[rows] == individual[cols]
        is_other_session = session[rows] != session[cols]
        same.append(difference[is_same & is_other_session])
        different.append(difference[~is_same])
    return np.concatenate(same), np.concatenate(different)


def plot_differences(ax: plt.Axes, df: pd.DataFrame) -> None:
    same, different = get_differences(df)
    for label, values, color in [
        ("same individual", same, color_main),
        ("different individuals", different, color_other),
    ]:
        x = np.sort(values)
        y = 100 * np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, color=color, linewidth=2, label=f"{label} (median {np.median(x):.1f}%)")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Difference between two photos (%)")
    ax.set_ylabel("Share of photo pairs (%)")
    ax.set_title("Pairs of photos from different sessions", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    clean_axis(ax)


def get_fish_example() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    row = load_row("fish", "IMG_0410.JPG")
    image = utils.load_image(os.path.join(root_fish, row["path"])).convert("RGB")
    mask = load_masks("fish_fish", row["image_id"])
    line = longest_distance_one_mask(mask)
    points = RulerNetGrid().predict(image).points
    return np.array(image), [mask], line, points


def get_seahorse_example() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    row = load_row("seahorses", "001 03-01-2018/06A.JPG")
    image = utils.load_image(os.path.join(root_seahorses, row["path"])).convert("RGB")
    mask = connect_parts(load_masks("seahorses_animal_005", row["image_id"]))
    line = get_centerline(mask)
    points = RulerNetGrid().predict(image).points
    return np.array(image), [mask], line, points


def get_newt_example() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    row = load_row("newts", "Week 1/IMG_2096_F1811.JPG")
    image = utils.load_image(os.path.join(root_newts, row["path"])).convert("RGB")
    head, cloaca = load_masks("newts", row["image_id"])
    line = longest_distance_two_masks(head, cloaca)
    points = RulerNetGrid().predict(image).points
    return np.array(image), [head, cloaca], line, points


def get_turtle_example() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    row = load_row("turtles", "417161935_768389993.jpg")
    image = utils.load_image(os.path.join(root_turtles, row["path"])).convert("RGB")
    carapace, head = load_masks("turtles_shell_head", row["image_id"])
    line = get_back_curve(carapace, head, 45)
    points = LaserPoints(16).predict(image, carapace).points
    return np.array(image), [carapace, head], line, points


def draw_masks(image: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    height, width = image.shape[:2]
    result = image.astype(float)
    for mask in masks:
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        result[mask] = 0.45 * result[mask] + 0.55 * np.array(color_mask)
    return result.astype(np.uint8)


def figure_datasets(path: str, max_size: int = 1000) -> None:
    examples = [
        ("Fish", get_fish_example()),
        ("Seahorse", get_seahorse_example()),
        ("Newt", get_newt_example()),
        ("Turtle", get_turtle_example()),
    ]
    ratios = [example[0].shape[1] / example[0].shape[0] for _, example in examples]
    height = 12 / sum(ratios)
    fig, axes = plt.subplots(
        2,
        len(examples),
        figsize=(12, 2 * height + 0.4),
        gridspec_kw={"width_ratios": ratios, "wspace": 0.03, "hspace": 0.03},
    )
    for i, (title, (image, masks, line, points)) in enumerate(examples):
        scale = max_size / max(image.shape[:2])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        line = line * scale
        points = points * scale
        axes[0, i].imshow(image)
        axes[0, i].set_title(title, fontsize=15)
        axes[1, i].imshow(draw_masks(image, masks))
        axes[1, i].plot(line[:, 1], line[:, 0], color="yellow", linewidth=2.5)
        if title == "Turtle":
            axes[1, i].scatter(points[:, 0], points[:, 1], marker="x", color=color_scale, s=80, linewidth=3)
        else:
            axes[1, i].scatter(points[:, 0], points[:, 1], facecolor="none", edgecolor=color_scale, s=28, linewidth=1.8)
        for ax in axes[:, i]:
            ax.axis("off")
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
    fig.savefig(path, dpi=180, bbox_inches="tight", pil_kwargs={"quality": 89})
    plt.close(fig)


def figure_fish(path: str) -> None:
    fish = load_fish()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    plot_histogram(axes[0], fish["length"], (25, 50), "Fish length (cm)")
    plot_agreement(
        axes[1],
        fish["length_true_scale"],
        fish["length"],
        (25, 50),
        "Length with the reference scale (cm)",
        "Length with the detected ruler (cm)",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_seahorses(path: str) -> None:
    seahorses = load_seahorses()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    plot_histogram(ax, seahorses["length"], (0, 20), "Seahorse length (cm)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_newts(path: str) -> None:
    newts = load_newts()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    plot_histogram(axes[0], newts["length"], (4, 12), "Head to cloaca (cm)")
    plot_differences(axes[1], newts)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_newts_hand(path: str) -> None:
    newts = load_newts()
    hand = pd.read_csv(os.path.join(root_results, "newts_hand.csv")).set_index("identity")
    same_week = newts[(newts["year"] == 2024) & (newts["week"] == -2)]
    hand["length"] = same_week.groupby("identity")["length"].median()
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    plot_agreement(ax, hand["length_hand"], hand["length"], (5.8, 8.6), "Measured by hand (cm)", "Measured from photos (cm)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_turtles(path: str) -> None:
    turtles = load_turtles()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    plot_histogram(axes[0], turtles["length"], (20, 60), "Carapace length (cm)")
    plot_differences(axes[1], turtles)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_turtles_encounters(path: str) -> None:
    measured = load_turtles().dropna(subset="length")
    n_encounters = measured.groupby("individual")["session"].nunique()
    repeated = measured[measured["individual"].isin(n_encounters.index[n_encounters > 1])]
    order = repeated.groupby("individual")["length"].median().sort_values().index

    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = 0
    ticks = []
    labels = []
    for i, individual in enumerate(order):
        start = x
        df_individual = repeated[repeated["individual"] == individual].sort_values("date")
        for _, df_session in df_individual.groupby("session", sort=False):
            ax.scatter([x] * len(df_session), df_session["length"], s=28, color=color_main, edgecolor="white", zorder=2)
            ax.scatter(x, df_session["length"].median(), s=200, marker="_", color=color_median, linewidth=2, zorder=3)
            ticks.append(x)
            labels.append(df_session["date"].iloc[0][:10])
            x += 1
        if i % 2 == 0:
            ax.axvspan(start - 0.5, x - 0.5, color="#f4f4f4", zorder=0)
        ax.text((start + x - 1) / 2, 1.01, f"{i + 1}", transform=ax.get_xaxis_transform(), ha="center")
    ax.scatter([], [], s=28, color=color_main, label="one photo")
    ax.scatter([], [], s=200, marker="_", color=color_median, linewidth=2, label="median of the encounter")
    ax.set_xticks(ticks, labels, rotation=90)
    ax.set_xlim(-0.5, x - 0.5)
    ax.set_ylabel("Carapace length (cm)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.05), ncol=2)
    clean_axis(ax)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


FIGURES = {
    "datasets.jpg": figure_datasets,
    "fish_plots.pdf": figure_fish,
    "seahorses_plots.pdf": figure_seahorses,
    "newts_plots.pdf": figure_newts,
    "newts_hand.pdf": figure_newts_hand,
    "turtles_plots.pdf": figure_turtles,
    "turtles_encounters.pdf": figure_turtles_encounters,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    parser.add_argument("--output", default=root_figures)
    args = parser.parse_args()

    matplotlib.use("Agg")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    os.makedirs(args.output, exist_ok=True)
    for name in args.figures:
        path = os.path.join(args.output, name)
        FIGURES[name](path)
        print(path)


if __name__ == "__main__":
    main()
