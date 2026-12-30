from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.capi.onnxruntime_pybind11_state import InvalidArgument
from PIL import Image
from scipy.optimize import least_squares

IMAGE_SIZE = 768


@dataclass
class Ruler:
    origin: np.ndarray
    spacing: float
    ratio: float
    points: np.ndarray
    direction: np.ndarray
    pixels_per_cm: float

    @classmethod
    def not_found(cls) -> Ruler:
        return cls(
            origin=np.full(2, np.nan),
            spacing=np.nan,
            ratio=np.nan,
            points=np.zeros((0, 2)),
            direction=np.full(2, np.nan),
            pixels_per_cm=np.nan,
        )


class RulerNet:
    def __init__(self) -> None:
        model_path = hf_hub_download(repo_id="ymp5078/RulerNet", filename="model.onnx")
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def preprocess(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray, float]:
        w, h = image.size
        scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        left = (IMAGE_SIZE - new_w) // 2
        top = (IMAGE_SIZE - new_h) // 2

        resized = np.array(image.resize((new_w, new_h)), dtype=np.float32) / 255
        padded = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
        padded[top : top + new_h, left : left + new_w] = resized
        tensor = np.transpose(padded, (2, 0, 1))[np.newaxis]
        return tensor, np.array([left, top]), scale

    def predict(self, image: Image.Image) -> Ruler:
        tensor, padding, scale = self.preprocess(image)
        try:
            origin, spacing, ratio, direction, points_info = self.session.run(None, {"input": tensor})
        except InvalidArgument:
            # The model fails when it detects no marks.
            return Ruler.not_found()
        origin = origin[0, 0]
        spacing = float(spacing[0, 0])
        ratio = float(ratio[0, 0])
        direction = direction[0]
        n_marks = int(points_info[0, 0])
        if spacing <= 0:
            return Ruler.not_found()

        min_xy = points_info[0, 1:3]
        max_xy = points_info[0, 3:5]
        n = np.arange(-n_marks, n_marks + 2)
        offsets = mark_offsets(n, spacing, ratio)
        points = origin + offsets[:, np.newaxis] * direction
        inside = np.all((points >= min_xy) & (points <= max_xy), axis=1)
        points = (points[inside] - padding) / scale
        if len(points) < 2:
            return Ruler.not_found()

        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return Ruler(
            origin=(origin - padding) / scale,
            spacing=spacing / scale,
            ratio=ratio,
            points=points,
            direction=direction,
            pixels_per_cm=float(np.median(gaps)),
        )


class RulerNetGrid(RulerNet):
    marks_name = "/GatherND_2_output_0"

    def __init__(self, line_tol: float = 5, grid_tol: float = 0.2, min_marks: int = 4, min_share: float = 0.6, max_ratio_change: float = 0.1) -> None:
        self.line_tol = line_tol
        self.grid_tol = grid_tol
        self.min_marks = min_marks
        self.min_share = min_share
        self.max_ratio_change = max_ratio_change

        # The detected marks are not a standard output of the model.
        model_path = hf_hub_download(repo_id="ymp5078/RulerNet", filename="model.onnx")
        model = onnx.load(model_path)
        model.graph.output.append(onnx.ValueInfoProto(name=self.marks_name))
        self.session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    def detect_marks(self, tensor: np.ndarray) -> np.ndarray:
        try:
            return self.session.run([self.marks_name], {"input": tensor})[0].astype(np.float64)
        except InvalidArgument:
            return np.zeros((0, 2))

    def predict(self, image: Image.Image) -> Ruler:
        tensor, padding, scale = self.preprocess(image)
        marks = self.detect_marks(tensor)
        n_detected = len(marks)
        if n_detected < self.min_marks:
            return Ruler.not_found()
        marks = marks[find_line(marks, self.line_tol)]
        if len(marks) < self.min_marks:
            return Ruler.not_found()

        center = marks.mean(axis=0)
        direction = np.linalg.svd(marks - center)[2][0]
        positions = (marks - center) @ direction
        order = np.argsort(positions)
        marks = marks[order]
        positions = positions[order]

        start, spacing, ratio, numbers, inliers = fit_grid(positions, self.grid_tol, self.max_ratio_change)
        if inliers.sum() < max(self.min_marks, self.min_share * n_detected):
            return Ruler.not_found()

        # Some marks may be missing, so the scale is computed from the fitted ones.
        all_numbers = np.arange(numbers[inliers].min(), numbers[inliers].max() + 1)
        gaps = np.diff(mark_offsets(all_numbers, spacing, ratio))

        return Ruler(
            origin=(center + start * direction - padding) / scale,
            spacing=spacing / scale,
            ratio=ratio,
            points=(marks[inliers] - padding) / scale,
            direction=direction,
            pixels_per_cm=float(np.median(gaps)) / scale,
        )


class LaserPoints:
    def __init__(
        self,
        distance_cm: float,
        min_score: float = 3,
        min_ratio: float = 1.3,
        min_pair_ratio: float = 1.2,
        max_offset: float = 0.055,
        max_angle: float = 10,
        object_cm: tuple[float, float] = (25, 65),
    ) -> None:
        self.distance_cm = distance_cm
        self.min_score = min_score
        self.min_ratio = min_ratio
        self.min_pair_ratio = min_pair_ratio
        self.max_offset = max_offset
        self.max_angle = max_angle
        self.object_cm = object_cm

    def get_scores(self, image: Image.Image) -> np.ndarray:
        red, green, blue = cv2.split(np.array(image, dtype=np.float32))
        return self.normalize_spots(green - (red + blue) / 2, 1.5, 6)

    # The dots are tiny and blue-green, while algae are yellow-green.
    def get_pair_scores(self, image: Image.Image) -> np.ndarray:
        red, green, blue = cv2.split(np.array(image, dtype=np.float32))
        return self.normalize_spots(green + blue / 2 - 1.5 * red, 1, 4)

    def normalize_spots(self, values: np.ndarray, sigma_spot: float, sigma_background: float) -> np.ndarray:
        spots = cv2.GaussianBlur(values, (0, 0), sigma_spot) - cv2.GaussianBlur(values, (0, 0), sigma_background)
        noise = np.sqrt(cv2.GaussianBlur(spots**2, (0, 0), 20)) + 2
        return spots / noise

    def get_best_spots(self, scores: np.ndarray, mask: None | np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        if mask is not None:
            inside = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            scores[~inside] = -np.inf

        points = []
        best_scores = []
        for _ in range(n):
            y, x = np.unravel_index(scores.argmax(), scores.shape)
            points.append([x, y])
            best_scores.append(scores[y, x])
            cv2.circle(scores, (int(x), int(y)), 14, -np.inf, -1)
        return np.array(points, dtype=np.float64), np.array(best_scores)

    # The two dots must be clearly stronger than any other spot.
    def find_brightest(self, image: Image.Image, mask: None | np.ndarray) -> None | np.ndarray:
        points, scores = self.get_best_spots(self.get_scores(image), mask, 3)
        if scores[1] < self.min_score or scores[1] < self.min_ratio * scores[2]:
            return None
        return points[:2]

    # The lasers are fixed to the camera, so the dots are level and their middle is close to the middle of the photo.
    def find_level_pair(self, image: Image.Image, mask: None | np.ndarray) -> None | np.ndarray:
        points, scores = self.get_best_spots(self.get_pair_scores(image), mask, 30)
        object_width = None
        if mask is not None:
            columns = np.flatnonzero(mask.any(axis=0))
            object_width = columns[-1] - columns[0]

        pairs = []
        pair_scores = []
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if self.is_possible_pair(points[i], points[j], image.width, object_width):
                    pairs.append(points[[i, j]])
                    pair_scores.append(min(scores[i], scores[j]))
        if len(pairs) == 0:
            return None

        order = np.argsort(pair_scores)[::-1]
        best_score = pair_scores[order[0]]
        second_score = pair_scores[order[1]] if len(order) > 1 else 0
        if best_score < self.min_score or best_score < self.min_pair_ratio * second_score:
            return None
        return pairs[order[0]]

    def is_possible_pair(self, point1: np.ndarray, point2: np.ndarray, image_width: int, object_width: None | float) -> bool:
        offset = abs((point1[0] + point2[0]) / 2 - image_width / 2)
        if offset > self.max_offset * image_width:
            return False
        dx, dy = np.abs(point2 - point1)
        if np.degrees(np.arctan2(dy, dx)) > self.max_angle:
            return False
        if object_width is None:
            return True
        object_cm = object_width / np.hypot(dx, dy) * self.distance_cm
        return self.object_cm[0] <= object_cm <= self.object_cm[1]

    def predict(self, image: Image.Image, mask: None | np.ndarray = None) -> Ruler:
        points = self.find_brightest(image, mask)
        if points is None:
            points = self.find_level_pair(image, mask)
        if points is None:
            return Ruler.not_found()

        distance = np.linalg.norm(points[1] - points[0])
        spacing = float(distance / self.distance_cm)
        return Ruler(
            origin=points[0],
            spacing=spacing,
            ratio=1.0,
            points=points,
            direction=(points[1] - points[0]) / distance,
            pixels_per_cm=spacing,
        )


def mark_offsets(n: np.ndarray, spacing: float, ratio: float) -> np.ndarray:
    if ratio == 1:
        return spacing * n
    return spacing * (ratio**n - 1) / (ratio - 1)


def find_line(marks: np.ndarray, tol: float) -> np.ndarray:
    best = np.zeros(len(marks), dtype=bool)
    for i in range(len(marks)):
        for j in range(i + 1, len(marks)):
            direction = marks[j] - marks[i]
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            normal = np.array([-direction[1], direction[0]]) / norm
            inliers = np.abs((marks - marks[i]) @ normal) <= tol
            if inliers.sum() > best.sum():
                best = inliers
    return best


def find_grid(positions: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    typical_gap = np.median(np.diff(positions))
    best_key = (0, 0)
    best_numbers = np.zeros(len(positions))
    best_inliers = np.zeros(len(positions), dtype=bool)
    if typical_gap <= 0:
        return best_numbers, best_inliers
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = positions[j] - positions[i]
            count = round(distance / typical_gap)
            if count == 0:
                continue
            spacing = distance / count
            if abs(spacing / typical_gap - 1) > 0.2:
                continue
            exact = (positions - positions[i]) / spacing
            numbers = np.round(exact)
            errors = np.abs(exact - numbers)
            inliers = errors <= tol
            key = (inliers.sum(), -errors[inliers].mean())
            if key > best_key:
                best_key = key
                best_numbers = numbers
                best_inliers = inliers
    return best_numbers, best_inliers


# The spacing between marks changes by a constant ratio when the ruler is photographed at an angle.
def fit_grid(positions: np.ndarray, tol: float, max_ratio_change: float, min_marks: int = 6) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    numbers, inliers = find_grid(positions, tol)
    if inliers.sum() < 2:
        return 0.0, 0.0, 1.0, numbers, inliers
    spacing, start = np.polyfit(numbers[inliers], positions[inliers], 1)
    regular = (float(start), float(spacing), 1.0, numbers, inliers)

    def is_better(grid: tuple, other: tuple) -> bool:
        n_marks = grid[4].sum()
        n_other = other[4].sum()
        if n_marks < min_marks or abs(grid[2] - 1) > max_ratio_change:
            return False
        smaller_error = grid_error(positions, *grid) < 0.5 * grid_error(positions, *other)
        return bool(n_marks >= n_other + 2 or (n_marks >= n_other and smaller_error))

    # The numbering is ambiguous when a long part of the ruler is hidden. It changes only if the original one fits clearly worse even with perspective.
    same_numbering = refine_grid(positions, tol, float(start), float(spacing), 1.001, numbers, inliers)
    new_numbering = find_perspective_grid(positions, tol, max_ratio_change)
    if new_numbering is not None and is_better(new_numbering, regular) and is_better(new_numbering, same_numbering):
        return new_numbering
    if is_better(same_numbering, regular):
        return same_numbering
    return regular


def find_perspective_grid(positions: np.ndarray, tol: float, max_ratio_change: float, n_ratios: int = 41) -> None | tuple[float, float, float, np.ndarray, np.ndarray]:
    typical_gap = np.median(np.diff(positions))
    best_key = (0, 0)
    best = None
    for ratio in np.linspace(1 - max_ratio_change, 1 + max_ratio_change, n_ratios):
        k = (ratio - 1) / typical_gap
        if abs(k) < 1e-9 or np.min(1 + k * positions) < 0.1:
            continue
        # The marks are regular after this transformation.
        straight = np.log1p(k * positions) / k
        numbers, inliers = find_grid(straight, tol)
        if inliers.sum() < 3:
            continue
        slope, intercept = np.polyfit(numbers[inliers], straight[inliers], 1)
        errors = np.abs(straight - intercept - slope * numbers) / slope
        key = (inliers.sum(), -errors[inliers].mean())
        if key > best_key:
            best_key = key
            initial_ratio = np.exp(k * slope)
            initial_spacing = np.exp(k * intercept) * (initial_ratio - 1) / k
            initial_start = np.expm1(k * intercept) / k
            best = (initial_start, initial_spacing, initial_ratio, numbers, inliers)
    if best is None:
        return None
    return refine_grid(positions, tol, *best)


def refine_grid(positions: np.ndarray, tol: float, start: float, spacing: float, ratio: float, numbers: np.ndarray, inliers: np.ndarray, n_steps: int = 3) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    for _ in range(n_steps):
        if inliers.sum() < 3:
            break
        selected_numbers = numbers[inliers]
        selected_positions = positions[inliers]
        result = least_squares(
            lambda x: x[0] + mark_offsets(selected_numbers, x[1], x[2]) - selected_positions,
            x0=[start, spacing, ratio],
            x_scale=[spacing, spacing, 0.01],
        )
        start, spacing, ratio = (float(x) for x in result.x)
        if ratio == 1:
            exact = (positions - start) / spacing
        else:
            inside = np.maximum(1 + (positions - start) * (ratio - 1) / spacing, 1e-9)
            exact = np.log(inside) / np.log(ratio)
        numbers = np.round(exact)
        inliers = np.abs(exact - numbers) <= tol
    return start, spacing, ratio, numbers, inliers


def grid_error(positions: np.ndarray, start: float, spacing: float, ratio: float, numbers: np.ndarray, inliers: np.ndarray) -> float:
    if not inliers.any():
        return np.inf
    fitted = start + mark_offsets(numbers[inliers], spacing, ratio)
    return float(np.abs(positions[inliers] - fitted).mean())
