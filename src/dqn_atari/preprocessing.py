"""Atari image preprocessing for DQN.

The pipeline follows the 2013 DQN paper in spirit:

1. Convert an RGB frame to a single-channel luminance image.
2. Resize it to 84x84.
3. Keep the result as uint8.
4. Stack the last four frames along a new leading channel axis.

Tensor layout
-------------
A single frame is a NumPy array of shape ``(H, W) = (84, 84)`` with dtype
``uint8``. A frame stack is ``(stack_size, H, W) = (4, 84, 84)`` with dtype
``uint8``. The training pipeline converts a batch of stacks into a float32
PyTorch tensor of shape ``(batch_size, 4, 84, 84)`` with pixel values in
``[0, 1]``; that conversion lives in the replay buffer/agent, not here.
"""

from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np
from PIL import Image

IMAGE_HEIGHT = 84
IMAGE_WIDTH = 84
IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)

# Rec. 601 luminance coefficients, the same idea as the reference repo's
# [0.299, 0.587, 0.114] grayscale conversion.
_RGB_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def rgb_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB frame to a uint8 grayscale image.

    Parameters
    ----------
    frame:
        Array of shape ``(H, W, 3)`` (or an already grayscale ``(H, W)``
        array, which is returned unchanged as a copy).

    Returns
    -------
    np.ndarray
        Grayscale array of shape ``(H, W)`` with dtype ``uint8``.
    """
    frame = np.asarray(frame)
    if frame.ndim == 2:
        return frame.astype(np.uint8, copy=True)

    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(
            f"Expected an RGB frame of shape (H, W, 3), got {frame.shape}."
        )

    # Work in float32 for the dot product, then round and clip back to uint8.
    gray = np.dot(frame[..., :3].astype(np.float32), _RGB_WEIGHTS)
    return np.rint(gray).clip(0, 255).astype(np.uint8)


def resize_grayscale(
    image: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE
) -> np.ndarray:
    """Resize a 2D grayscale image to ``(height, width)`` using bilinear resampling.

    Returns a uint8 array of shape ``(height, width)``.
    """
    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got shape {image.shape}."
        )

    height, width = size
    pil_image = Image.fromarray(image, mode="L")
    resized = pil_image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def preprocess_frame(
    frame: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE
) -> np.ndarray:
    """Convert an RGB frame to a resized uint8 grayscale frame.

    Accepts ``(H, W, 3)`` RGB input and returns ``(height, width)`` uint8.
    """
    return resize_grayscale(rgb_to_grayscale(frame), size)


class FrameStack:
    """Maintain a rolling stack of the last ``stack_size`` preprocessed frames.

    ``reset()`` fills the stack with zero frames so an episode begins with a
    deterministic "no history" state. This is a design choice: the original
    paper did not specify an exact padding rule, and some implementations
    instead repeat the first frame. Zero padding is simple and avoids leaking
    the first observation into four slots.
    """

    def __init__(
        self,
        stack_size: int = 4,
        frame_size: Tuple[int, int] = IMAGE_SIZE,
    ) -> None:
        if stack_size <= 0:
            raise ValueError("stack_size must be positive.")

        self.stack_size = int(stack_size)
        self.height, self.width = frame_size
        self._frames: deque[np.ndarray] = deque(maxlen=self.stack_size)
        self.reset()

    def reset(self) -> None:
        """Reset the stack to ``stack_size`` zero frames."""
        self._frames.clear()
        for _ in range(self.stack_size):
            self._frames.append(
                np.zeros((self.height, self.width), dtype=np.uint8)
            )

    def append(self, frame: np.ndarray) -> None:
        """Append one observation (RGB or grayscale) to the rolling stack."""
        processed = preprocess_frame(frame, (self.height, self.width))
        self._frames.append(processed)

    def stack(self) -> np.ndarray:
        """Return the current stack as ``(stack_size, H, W)`` uint8."""
        return np.stack(list(self._frames), axis=0)

    @property
    def state(self) -> np.ndarray:
        """Alias for :meth:`stack` used by the training loop."""
        return self.stack()

    def __len__(self) -> int:
        return len(self._frames)


if __name__ == "__main__":  # pragma: no cover - lightweight manual check
    dummy = np.zeros((210, 160, 3), dtype=np.uint8)
    dummy[..., 0] = 255  # pure red
    gray = preprocess_frame(dummy)
    print("preprocessed shape:", gray.shape, "dtype:", gray.dtype)

    stack = FrameStack(stack_size=4)
    for _ in range(4):
        stack.append(dummy)
    print("stack shape:", stack.state.shape, "dtype:", stack.state.dtype)
