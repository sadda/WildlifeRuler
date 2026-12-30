import os
from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from .cache import MaskCacheMixin
from .carapace import get_back_curve, is_near_edge
from .centerline import best_mask_for_class, fill_mask_axis_1, get_centerline, longest_distance_one_mask, longest_distance_two_masks


class Method(ABC):
    @abstractmethod
    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        pass


class MethodSAM3(MaskCacheMixin, Method):
    def __init__(self, model, processor, prompt: str, min_area: int = 100, threshold: float = 0.5, cache_path: None | str = None) -> None:
        self.model = model
        self.processor = processor
        self.prompt = prompt
        self.min_area = min_area
        self.threshold = threshold
        super().__init__(cache_path)

    def cache_config(self) -> dict:
        return {
            "model": self.model.config.name_or_path,
            "prompt": self.prompt,
            "min_area": self.min_area,
            "threshold": self.threshold,
        }

    @abstractmethod
    def centerline_from_mask(self, mask: np.ndarray) -> None | np.ndarray:
        pass

    def _get_masks(self, image: Image.Image, prompt: str) -> list[np.ndarray]:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(outputs, threshold=self.threshold, mask_threshold=0.5, target_sizes=[(image.height, image.width)])[0]

        masks = []
        order = results["scores"].argsort(descending=True)
        for m in results["masks"][order]:
            m = m.cpu().numpy().astype(bool)
            if m.sum() > self.min_area:
                masks.append(m)
        return masks

    def _get_best_mask(self, image: Image.Image, prompt: str) -> None | np.ndarray:
        masks = self._get_masks(image, prompt)
        if len(masks) == 0:
            return None
        elif len(masks) > 1:
            print("Image has too many masks. Taking only the one with the highest score.")
        return masks[0]

    def compute_mask(self, image: Image.Image) -> None | np.ndarray:
        return self._get_best_mask(image, self.prompt)

    def extract_centerline(self, image: Image.Image, image_id: None | str = None) -> None | np.ndarray:
        mask = self.extract_mask(image, image_id)
        if mask is None:
            return None
        return self.centerline_from_mask(mask)


class LongestLine(MethodSAM3):
    def centerline_from_mask(self, mask: np.ndarray) -> None | np.ndarray:
        return longest_distance_one_mask(mask)


class Skeleton(MethodSAM3):
    def __init__(self, *args, fill_gap: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fill_gap = fill_gap

    def centerline_from_mask(self, mask: np.ndarray) -> None | np.ndarray:
        if self.fill_gap:
            mask = fill_mask_axis_1(mask)
        return get_centerline(mask)


class TurtleCarapace(MethodSAM3):
    def __init__(
        self,
        *args,
        prompt: str = "shell",
        prompt_head: str = "head",
        threshold: float = 0.3,
        edge_margin: float = 0.01,
        max_tilt: float = 45,
        **kwargs,
    ) -> None:
        super().__init__(*args, prompt=prompt, threshold=threshold, **kwargs)
        self.prompt_head = prompt_head
        self.edge_margin = edge_margin
        self.max_tilt = max_tilt

    def cache_config(self) -> dict:
        config = super().cache_config()
        config["prompt_head"] = self.prompt_head
        return config

    # The mask has shape (2, height, width) with the carapace first and the head second. The head is empty if not found.
    def compute_mask(self, image: Image.Image) -> None | np.ndarray:
        carapace = self._get_best_mask(image, self.prompt)
        if carapace is None:
            return None
        head = self._get_best_mask(image, self.prompt_head)
        if head is None:
            head = np.zeros_like(carapace)
        return np.stack([carapace, head])

    def centerline_from_mask(self, mask: np.ndarray) -> None | np.ndarray:
        carapace, head = mask
        if not head.any():
            return None
        # A carapace close to the edge of the photo may be cut off.
        margin = int(self.edge_margin * max(carapace.shape))
        if is_near_edge(carapace, margin):
            return None
        return get_back_curve(carapace, head, self.max_tilt)


class HeadToCloaca(MaskCacheMixin, Method):
    def __init__(self, model: YOLO, cache_path: None | str = None) -> None:
        self.model = model
        super().__init__(cache_path)

    def cache_config(self) -> dict:
        return {"model": os.path.basename(self.model.ckpt_path)}

    # The mask has shape (2, height, width) with the head first and the cloaca second.
    def compute_mask(self, image: Image.Image) -> None | np.ndarray:
        result = self.model.predict(image, retina_masks=True)[0]

        mask_head = best_mask_for_class(result, [0])
        mask_cloaca = best_mask_for_class(result, [2, 3])
        if mask_head is None or mask_cloaca is None:
            return None

        return np.stack([mask_head, mask_cloaca])

    def extract_centerline(self, image: Image.Image, image_id: None | str = None) -> None | np.ndarray:
        mask = self.extract_mask(image, image_id)
        if mask is None:
            return None
        mask_head, mask_cloaca = mask
        return longest_distance_two_masks(mask_head, mask_cloaca)
