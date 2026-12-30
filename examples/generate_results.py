import argparse
import os
from collections.abc import Callable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm
from ultralytics import YOLO
from wildlife_datasets.datasets import NewtsKent, TurtlesOfSMSRC, WildlifeDataset

from wildlife_ruler.datasets import BarraRulerDataset445, SeaHorses
from wildlife_ruler.measure import measure_length
from wildlife_ruler.methods import HeadToCloaca, LongestLine, Method, Skeleton, TurtleCarapace
from wildlife_ruler.ruler import LaserPoints, Ruler, RulerNet, RulerNetGrid
from wildlife_ruler.segmentation import initialize_sam3

root_turtles = "/data/wildlife_datasets/data/TurtlesOfSMSRC"
root_fish = "/data/wildlife_datasets/ruler/BarraRulerDataset"
root_seahorses = "/data/wildlife_datasets/ruler/seahorse"
root_newts = "/data/wildlife_datasets/newts_kent"
root_masks = "/data/wildlife_datasets/ruler/masks"
root_results = "/data/wildlife_datasets/ruler/results"
path_newts_model = os.path.join(os.path.dirname(__file__), "..", "weights", "newt-detector.pt")


def select_indices(n_images: int, n: None | int) -> np.ndarray:
    if n is None or n >= n_images:
        return np.arange(n_images)
    return np.linspace(0, n_images - 1, n).astype(int)


def get_length_px(centerline: None | np.ndarray) -> float:
    if centerline is None:
        return np.nan
    return float(np.linalg.norm(np.diff(centerline, axis=0), axis=1).sum())


def save_overlay(image: Image.Image, centerline: None | np.ndarray, ruler: Ruler, path: str, max_size: int = 1200) -> None:
    scale = min(1, max_size / max(image.size))
    overlay = image.convert("RGB").resize((round(scale * image.width), round(scale * image.height)))
    draw = ImageDraw.Draw(overlay)
    if centerline is not None:
        points = scale * centerline[:, ::-1]
        draw.line([tuple(p) for p in points], fill="yellow", width=4)
    is_laser = len(ruler.points) == 2
    for x, y in scale * ruler.points:
        if is_laser:
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                draw.line([x + 8 * dx, y + 8 * dy, x + 24 * dx, y + 24 * dy], fill="red", width=6)
        else:
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline="red", width=2)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    overlay.save(path)


def generate(name: str, dataset: WildlifeDataset, method: Method, rulers: dict[str, Callable], n: None | int) -> pd.DataFrame:
    indices = select_indices(len(dataset), n)
    rows = []
    for i in tqdm(indices):
        image_id = dataset.metadata["image_id"].iloc[i]
        image = dataset.get_image(i)
        mask = method.extract_mask(image, image_id)
        centerline = method.extract_centerline(image, image_id)
        row = {
            "mask_found": mask is not None,
            "centerline_found": centerline is not None,
            "length_px": get_length_px(centerline),
        }
        for ruler_name, get_ruler in rulers.items():
            ruler = get_ruler(image, mask)
            row[f"pixels_per_cm_{ruler_name}"] = ruler.pixels_per_cm
            row[f"length_{ruler_name}"] = measure_length(centerline, ruler)
            save_overlay(image, centerline, ruler, os.path.join(root_results, f"{name}_{ruler_name}", f"{image_id}.jpg"))
        rows.append(row)

    metadata = dataset.metadata.iloc[indices].reset_index(drop=True)
    return pd.concat([metadata, pd.DataFrame(rows)], axis=1)


def get_rulernets() -> dict[str, Callable]:
    ruler_net = RulerNet()
    ruler_grid = RulerNetGrid()
    return {
        "net": lambda image, mask: ruler_net.predict(image),
        "grid": lambda image, mask: ruler_grid.predict(image),
    }


def run_turtles(n: None | int) -> pd.DataFrame:
    dataset = TurtlesOfSMSRC(root_turtles)
    # There are no lasers in the older photos.
    dataset = dataset.get_subset(dataset.metadata["date"] >= "2026-09-18")
    method = TurtleCarapace(*initialize_sam3(), cache_path=os.path.join(root_masks, "turtles_shell_head"))
    laser = LaserPoints(distance_cm=16)

    def get_laser(image: Image.Image, mask: None | np.ndarray) -> Ruler:
        if mask is None:
            return Ruler.not_found()
        return laser.predict(image, mask[0])

    results = generate("turtles", dataset, method, {"laser": get_laser}, n)

    encounters = results.dropna(subset="length_laser").groupby("encounter_id")["length_laser"].agg(["count", "median", "min", "max"])
    print(f"Encounters with a length: {len(encounters)} of {results['encounter_id'].nunique()}")
    encounters = encounters[encounters["count"] > 1]
    spread = 100 * (encounters["max"] - encounters["min"]) / encounters["median"]
    print("Difference between the longest and shortest length in an encounter (%):")
    print(spread.describe())
    return results


def run_fish(n: None | int) -> pd.DataFrame:
    dataset = BarraRulerDataset445(root_fish)
    method = LongestLine(*initialize_sam3(), prompt="fish", cache_path=os.path.join(root_masks, "fish_fish"))
    rulers = get_rulernets()
    results = generate("fish", dataset, method, rulers, n)

    results["length_true_scale"] = results["length_px"] / results["pixels_per_cm"]
    for name in rulers:
        results[f"error_{name}"] = 100 * (results[f"length_{name}"] / results["length_true_scale"] - 1)
    print("Absolute error (%):")
    print(results[["error_net", "error_grid"]].abs().describe())
    return results


def run_seahorses(n: None | int) -> pd.DataFrame:
    dataset = SeaHorses(root_seahorses)
    # Every photo contains a seahorse, so even detections with a low score are accepted.
    method = Skeleton(*initialize_sam3(), prompt="animal", threshold=0.05, fill_gap=True, cache_path=os.path.join(root_masks, "seahorses_animal_005"))
    ruler_grid = RulerNetGrid()
    return generate("seahorses", dataset, method, {"grid": lambda image, mask: ruler_grid.predict(image)}, n)


def run_newts(n: None | int) -> pd.DataFrame:
    dataset = NewtsKent(root_newts)
    method = HeadToCloaca(YOLO(path_newts_model), cache_path=os.path.join(root_masks, "newts"))
    return generate("newts", dataset, method, get_rulernets(), n)


if __name__ == "__main__":
    runs = {
        "turtles": run_turtles,
        "fish": run_fish,
        "seahorses": run_seahorses,
        "newts": run_newts,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=["all", *runs], default="all")
    parser.add_argument("--n", type=int, default=None, help="Number of evenly spaced images per dataset, all by default")
    args = parser.parse_args()

    names = list(runs) if args.dataset == "all" else [args.dataset]
    for name in names:
        print(f"Running {name}")
        results = runs[name](args.n)
        path = os.path.join(root_results, f"{name}.csv")
        results.to_csv(path, index=False)
        print(results.filter(regex="^(length|error|pixels)").describe())
        print(results[["mask_found", "centerline_found"]].mean())
        print(f"Saved {len(results)} rows to {path}")
