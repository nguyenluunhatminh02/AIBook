"""Chapter 14 / Lab 10: Intersection-over-Union and Non-Maximum Suppression.

Pure NumPy implementation, with no TensorFlow dependency.
Boxes use [x_min, y_min, x_max, y_max].
"""
import numpy as np


def intersection_over_union(box_a, box_b):
    a = np.asarray(box_a, dtype=float); b = np.asarray(box_b, dtype=float)
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes, scores, score_threshold=0.25, iou_threshold=0.5):
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError('Expected boxes shape (N, 4) and scores shape (N,)')
    candidates = np.flatnonzero(scores >= score_threshold)
    order = candidates[np.argsort(scores[candidates])[::-1]]
    kept = []
    while len(order):
        current = int(order[0]); kept.append(current)
        remaining = order[1:]
        order = np.array([idx for idx in remaining
                          if intersection_over_union(boxes[current], boxes[idx]) <= iou_threshold], dtype=int)
    return kept


def main():
    boxes = np.array([
        [10, 10, 60, 60], [13, 12, 58, 59], [70, 15, 110, 55], [8, 8, 25, 25]
    ], dtype=float)
    scores = np.array([0.92, 0.84, 0.88, 0.18])
    print('IoU(box0, box1):', round(intersection_over_union(boxes[0], boxes[1]), 3))
    kept = non_max_suppression(boxes, scores, score_threshold=0.25, iou_threshold=0.5)
    print('Kept box indices:', kept)
    for idx in kept:
        print(f'box={boxes[idx].tolist()}, score={scores[idx]:.2f}')


if __name__ == '__main__':
    main()
