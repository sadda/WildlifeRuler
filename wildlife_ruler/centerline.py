from itertools import combinations

import cv2
import networkx as nx
import numpy as np
import torch
from scipy.ndimage import binary_erosion, label
from scipy.spatial import ConvexHull, cKDTree, distance_matrix
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize
from ultralytics.engine.results import Results


def best_mask_for_class(result: Results, class_ids: list[int]) -> None | np.ndarray:
    if result.masks is None or result.boxes is None:
        return None

    conf = result.boxes.conf
    cls = torch.as_tensor(result.boxes.cls)

    class_ids_tensor = torch.as_tensor(class_ids, device=cls.device)
    valid = torch.isin(cls, class_ids_tensor)
    idx = valid.nonzero(as_tuple=True)[0]
    if len(idx) == 0:
        return None

    best = idx[conf[idx].argmax()]
    mask = result.masks.data[best]
    return to_binary_mask(mask)


def boundary(mask: np.ndarray) -> np.ndarray:
    eroded = binary_erosion(mask)
    return mask & ~eroded


def get_parts(mask: np.ndarray, min_ratio: float) -> list[np.ndarray]:
    labeled, _ = label(mask)
    areas = np.bincount(labeled.ravel())
    areas[0] = 0
    keep = np.flatnonzero(areas > min_ratio * areas.sum())
    return [labeled == i for i in keep]


# All points are (x, y).
def get_boundary_points(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(boundary(mask))[:, ::-1].astype(np.float64)


# Returns the average direction between the closest points of the two parts.
def get_gap_direction(points1: np.ndarray, points2: np.ndarray, max_distance: float) -> np.ndarray:
    distances, idx = cKDTree(points2).query(points1)
    close = distances <= max_distance
    direction = (points2[idx[close]] - points1[close]).mean(axis=0)
    return direction / np.linalg.norm(direction)


# The strap cuts the part along a straight line. Finds the line with the most points and splits it into connected pieces.
def get_border_pieces(
    points: np.ndarray,
    direction: np.ndarray,
    max_depth: float,
    tol: float,
    max_missing: float,
    max_angle: float = 20,
) -> list[np.ndarray]:
    best_count = 0
    for angle in np.deg2rad(np.arange(-max_angle, max_angle + 1)):
        cos, sin = np.cos(angle), np.sin(angle)
        normal = np.array([cos * direction[0] - sin * direction[1], sin * direction[0] + cos * direction[1]])
        along = points @ normal
        values = np.sort(along)
        counts = np.searchsorted(values, values + tol, side="right") - np.arange(len(values))
        counts[values < values[-1] - max_depth] = 0
        i = counts.argmax()
        if counts[i] > best_count:
            best_count = counts[i]
            border = points[(along >= values[i]) & (along <= values[i] + tol)]
            across = border @ np.array([-normal[1], normal[0]])

    order = across.argsort()
    breaks = np.flatnonzero(np.diff(across[order]) > max_missing) + 1
    return np.split(border[order], breaks)


# Returns the pieces with the closest means. Pieces much shorter than the longest one are ignored.
def get_closest_pieces(
    pieces1: list[np.ndarray],
    pieces2: list[np.ndarray],
    min_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    max_len1 = max(len(piece) for piece in pieces1)
    max_len2 = max(len(piece) for piece in pieces2)
    pieces1 = [piece for piece in pieces1 if len(piece) >= min_ratio * max_len1]
    pieces2 = [piece for piece in pieces2 if len(piece) >= min_ratio * max_len2]
    means1 = np.array([piece.mean(axis=0) for piece in pieces1])
    means2 = np.array([piece.mean(axis=0) for piece in pieces2])
    distances = cdist(means1, means2)
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    return pieces1[i], pieces2[j]


# Fills the trapezoid between the closest border pieces of the two parts.
def connect_two_parts(part1: np.ndarray, part2: np.ndarray, distance: float, tol_ratio: float) -> np.ndarray:
    points1 = get_boundary_points(part1)
    points2 = get_boundary_points(part2)
    close1 = get_close_points(points1, points2, 2 * distance)
    close2 = get_close_points(points2, points1, 2 * distance)
    direction = get_gap_direction(close1, close2, 1.3 * distance)

    max_depth = 0.1 * distance
    tol = max(tol_ratio * distance, 2)
    max_missing = max(tol_ratio * distance, 5)
    pieces1 = get_border_pieces(close1, direction, max_depth, tol, max_missing)
    pieces2 = get_border_pieces(close2, -direction, max_depth, tol, max_missing)
    piece1, piece2 = get_closest_pieces(pieces1, pieces2)
    corners = np.concatenate([piece1[[0, -1]], piece2[[0, -1]]]).round().astype(np.int32)
    connected = (part1 | part2).astype(np.uint8)
    cv2.fillConvexPoly(connected, cv2.convexHull(corners), 1)
    return connected > 0


def get_close_points(points: np.ndarray, other: np.ndarray, max_distance: float) -> np.ndarray:
    distances, _ = cKDTree(other).query(points)
    return points[distances <= max_distance]


def get_distance(part1: np.ndarray, part2: np.ndarray) -> float:
    distances, _ = cKDTree(get_boundary_points(part1)).query(get_boundary_points(part2))
    return distances.min()


# Connects the closest parts until there is only one. Parts smaller than min_ratio of the mask are removed.
def connect_parts(mask: np.ndarray, min_ratio: float = 0.03, tol_ratio: float = 0.05) -> np.ndarray:
    mask = mask > 0
    if not mask.any():
        return mask
    rows, cols = np.nonzero(mask)
    crop = np.s_[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    parts = get_parts(np.pad(mask[crop], 1), min_ratio)
    while len(parts) > 1:
        pairs = list(combinations(range(len(parts)), 2))
        distances = [get_distance(parts[i], parts[j]) for i, j in pairs]
        closest = int(np.argmin(distances))
        i, j = pairs[closest]
        connected = connect_two_parts(parts[i], parts[j], distances[closest], tol_ratio)
        parts = [part for k, part in enumerate(parts) if k not in (i, j)] + [connected]

    filled = np.zeros_like(mask)
    filled[crop] = parts[0][1:-1, 1:-1]
    return filled


def get_centerline(mask: None | np.ndarray) -> None | np.ndarray:
    if mask is None:
        return None

    mask = mask > 0
    if not mask.any():
        return None

    # Skeletonizing only the object is much faster than the whole image.
    rows, cols = np.nonzero(mask)
    offset = np.array([rows.min() - 1, cols.min() - 1])
    mask = np.pad(mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1], 1)

    # Skeletonize
    skeleton = skeletonize(mask).astype(np.uint8)

    # Build graph from skeleton pixels
    G = nx.Graph()
    ys, xs = np.where(skeleton)
    for y, x in zip(ys, xs):
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if 0 <= ny < skeleton.shape[0] and 0 <= nx_ < skeleton.shape[1]:
                    if skeleton[ny, nx_]:
                        G.add_edge((y, x), (ny, nx_))

    # Find endpoints (degree == 1)
    endpoints = [n for n in G.nodes if G.degree[n] == 1]

    # Longest path between endpoints (head ↔ tail)
    max_path = []
    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            try:
                path = nx.shortest_path(G, endpoints[i], endpoints[j])
                if len(path) > len(max_path):
                    max_path = path
            except nx.NetworkXNoPath:
                pass

    if len(max_path) == 0:
        return None

    return np.array(max_path) + offset


def longest_distance_one_mask(mask: None | np.ndarray) -> None | np.ndarray:
    if mask is None:
        return None

    pts = np.argwhere(mask)
    if len(pts) < 2:
        return None

    hull = pts[ConvexHull(pts).vertices]
    i, j = max_coords(distance_matrix(hull, hull))

    return np.array((hull[i], hull[j]))


def longest_distance_two_masks(mask1: None | np.ndarray, mask2: None | np.ndarray) -> None | np.ndarray:
    if mask1 is None or mask2 is None:
        return None

    b1 = np.argwhere(boundary(mask1))
    b2 = np.argwhere(boundary(mask2))

    if len(b1) == 0 or len(b2) == 0:
        return None

    i, j = max_coords(cdist(b1, b2))

    return np.array((b1[i], b2[j]))


def max_coords(A: np.ndarray):
    return np.unravel_index(np.argmax(A), A.shape)


def to_binary_mask(mask) -> np.ndarray:
    mask_bool = mask.data.cpu().detach().bool()
    if mask_bool.ndim == 2:
        return mask_bool.numpy()
    elif mask_bool.ndim == 3:
        assert mask_bool.shape[0] == 1
        return mask_bool[0].numpy()
    raise ValueError("Wrong input shape")
