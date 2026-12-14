"""Atari/Breakout extension scaffold inspired by the chapter exercise.

This file deliberately does not download or run Atari ROMs automatically.
Install Gymnasium Atari dependencies and ensure you have the required ROM
licenses before using an ALE environment. It demonstrates preprocessing and
frame stacking; it is not a complete trained superhuman Breakout agent.
"""
import numpy as np


def preprocess_frame(frame, out_height=84, out_width=84, crop_top=0.10, crop_bottom=0.95):
    """Grayscale, crop a typical Atari frame, and resize using nearest-neighbor."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError('Expected RGB/RGBA frame with shape [H, W, C]')
    rgb = frame[..., :3].astype(np.float32)
    gray = np.mean(rgb, axis=-1)
    # Crop away a small strip of the top HUD and bottom border; tune per environment.
    if not (0.0 <= crop_top < crop_bottom <= 1.0):
        raise ValueError('Require 0 <= crop_top < crop_bottom <= 1')
    y0 = int(round(crop_top * gray.shape[0]))
    y1 = max(y0 + 1, int(round(crop_bottom * gray.shape[0])))
    cropped = gray[y0:y1, :]
    y_idx = np.linspace(0, cropped.shape[0] - 1, out_height).astype(int)
    x_idx = np.linspace(0, cropped.shape[1] - 1, out_width).astype(int)
    resized = cropped[y_idx][:, x_idx]
    return (resized / 255.0).astype(np.float32)


def stack_frames(frames):
    if len(frames) not in (2, 3, 4):
        raise ValueError('Use 2–4 consecutive frames to retain motion information')
    processed = [preprocess_frame(frame) for frame in frames]
    return np.stack(processed, axis=-1)


def main():
    print('This is a preprocessing scaffold for the Chapter 18 Atari Breakout exercise.')
    print('It does not install/download ROMs or start a long Atari training run.')
    print('Create an ALE/Breakout environment only after reviewing the applicable ROM license.')


if __name__ == '__main__':
    main()
