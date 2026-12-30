import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .centerline import boundary


def is_near_edge(mask: np.ndarray, margin: int) -> bool:
    rows, cols = np.nonzero(mask)
    height, width = mask.shape
    return bool(rows.min() < margin or cols.min() < margin or rows.max() >= height - margin or cols.max() >= width - margin)


def get_axes(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    direction = (end - start) / np.linalg.norm(end - start)
    up = np.array([direction[1], -direction[0]])
    if up[1] > 0:
        up = -up
    return direction, up


def get_height_range(along: np.ndarray, heights: np.ndarray, position: float) -> tuple[float, float]:
    selected = heights[np.abs(along - position) < 1.5]
    return selected.min(), selected.max()


# The parts above and below the straight line are equal from above (0). The part above gets smaller towards the side view (1).
# It is negative when the part above is larger, so the carapace is seen over the back from the other side.
def get_side_view(heights: np.ndarray) -> float:
    area_above = (heights > 0).sum()
    area_below = (heights < 0).sum()
    if area_above > area_below:
        return float(area_below / area_above - 1)
    return float(1 - area_above / area_below)


def get_mask_points(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(mask)[:, ::-1].astype(np.float64)


def get_farthest_point(points: np.ndarray, point: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(points - point, axis=1)
    return points[distances.argmax()]


# The front is the top of the neck. The top is relative to the axis of the turtle.
def find_front(edge: np.ndarray, head: np.ndarray) -> np.ndarray:
    head_points = get_mask_points(head).astype(np.float32)
    corners = cv2.boxPoints(cv2.minAreaRect(head_points))
    candidates = edge[cdist(corners, edge).argmin(axis=1)]
    neck = candidates.mean(axis=0)
    tail = get_farthest_point(edge, neck)
    _, up = get_axes(tail, neck)
    return candidates[(candidates @ up).argmax()]


# The back is a straight line when seen from above and it moves towards the edge of the carapace when seen from the side.
def get_back_curve(carapace: np.ndarray, head: np.ndarray, max_tilt: float = 45, n_points: int = 400) -> None | np.ndarray:
    # All points are (x, y).
    edge = get_mask_points(boundary(carapace))
    front = find_front(edge, head)
    tail = get_farthest_point(edge, front)
    direction, up = get_axes(tail, front)

    # The upper side is not clear when the turtle is close to vertical.
    tilt = np.degrees(np.arctan2(abs(direction[1]), abs(direction[0])))
    if tilt > max_tilt:
        return None

    along = (edge - tail) @ direction
    heights = (edge - tail) @ up
    half_length = np.linalg.norm(front - tail) / 2
    low, high = get_height_range(along, heights, half_length)
    side_view = get_side_view((get_mask_points(carapace) - tail) @ up)
    middle_height = side_view * high if side_view >= 0 else -side_view * low
    middle = tail + half_length * direction + middle_height * up

    # Quadratic Bezier curve passing through the front, middle and tail.
    control = 2 * middle - (front + tail) / 2
    t = np.linspace(0, 1, n_points)[:, np.newaxis]
    curve = (1 - t) ** 2 * front + 2 * t * (1 - t) * control + t**2 * tail
    return curve[:, ::-1]
