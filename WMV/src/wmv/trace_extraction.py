from __future__ import annotations

import numpy as np

from .dino import PatchFeatures
from .schemas import Keypoint


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def _kmeans(x: np.ndarray, k: int, iterations: int, rng: np.random.Generator) -> np.ndarray:
    """Small dependency-free cosine k-means used on normalized DINO patches."""
    k = min(k, len(x))
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        similarity = _normalize(x) @ _normalize(np.asarray(centers)).T
        distance = 1.0 - similarity.max(axis=1)
        centers.append(x[int(np.argmax(distance))])
    centers = _normalize(np.asarray(centers))
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iterations):
        labels = np.argmax(_normalize(x) @ centers.T, axis=1)
        for j in range(k):
            members = x[labels == j]
            if len(members):
                centers[j] = _normalize(members.mean(axis=0, keepdims=True))[0]
    return labels


def _greedy_match(score: np.ndarray) -> dict[int, int]:
    """One-to-one maximum matching; scipy-free and sufficient for small K."""
    pairs = [(score[i, j], i, j) for i in range(score.shape[0]) for j in range(score.shape[1])]
    used_i: set[int] = set()
    used_j: set[int] = set()
    out: dict[int, int] = {}
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            out[j] = i
            used_i.add(i)
            used_j.add(j)
    return out


def _fps(coords: np.ndarray, n: int) -> np.ndarray:
    if len(coords) <= n:
        return np.arange(len(coords))
    chosen = [int(np.argmin(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)))]
    min_dist = np.full(len(coords), np.inf)
    for _ in range(1, n):
        min_dist = np.minimum(min_dist, np.sum((coords - coords[chosen[-1]]) ** 2, axis=1))
        chosen.append(int(np.argmax(min_dist)))
    return np.asarray(chosen)


class SemanticKeypointExtractor:
    """μ0-style DINO entity sampling on representative video frames.

    Per-frame clusters are temporally associated with a score combining DINO
    centroid cosine similarity and same-grid mask IoU. Quotas follow visible
    patch coverage with a minimum allocation, followed by entity-wise FPS.
    """

    def __init__(
        self,
        num_entities: int = 8,
        keypoint_budget: int = 32,
        min_per_entity: int = 1,
        feature_weight: float = 0.75,
        seed: int = 0,
    ):
        self.num_entities = num_entities
        self.keypoint_budget = keypoint_budget
        self.min_per_entity = min_per_entity
        self.feature_weight = feature_weight
        self.rng = np.random.default_rng(seed)

    def _cluster_and_propagate(self, features: np.ndarray) -> np.ndarray:
        t, gh, gw, dim = features.shape
        local = np.stack([
            _kmeans(features[i].reshape(-1, dim), self.num_entities, 20, self.rng).reshape(gh, gw)
            for i in range(t)
        ])
        identities = np.empty_like(local)
        identities[0] = local[0]
        next_identity = int(local[0].max()) + 1
        for frame in range(1, t):
            prev_ids = np.unique(identities[frame - 1])
            cur_ids = np.unique(local[frame])
            prev_centers = np.stack([features[frame - 1][identities[frame - 1] == i].mean(0) for i in prev_ids])
            cur_centers = np.stack([features[frame][local[frame] == j].mean(0) for j in cur_ids])
            cosine = _normalize(prev_centers) @ _normalize(cur_centers).T
            iou = np.zeros_like(cosine)
            for pi, identity in enumerate(prev_ids):
                pmask = identities[frame - 1] == identity
                for cj, cluster in enumerate(cur_ids):
                    cmask = local[frame] == cluster
                    iou[pi, cj] = (pmask & cmask).sum() / max((pmask | cmask).sum(), 1)
            match = _greedy_match(self.feature_weight * cosine + (1 - self.feature_weight) * iou)
            for cj, cluster in enumerate(cur_ids):
                identity = int(prev_ids[match[cj]]) if cj in match else next_identity
                if cj not in match:
                    next_identity += 1
                identities[frame][local[frame] == cluster] = identity
        return identities

    def extract(self, patches: PatchFeatures) -> list[Keypoint]:
        features = patches.features
        identities = self._cluster_and_propagate(features)
        ids, coverage = np.unique(identities, return_counts=True)
        coverage = coverage.astype(float) / coverage.sum()
        quotas = np.maximum(self.min_per_entity, np.floor(coverage * self.keypoint_budget).astype(int))
        while quotas.sum() > self.keypoint_budget:
            candidates = np.where(quotas > self.min_per_entity)[0]
            if not len(candidates):
                break
            quotas[candidates[np.argmax(quotas[candidates])]] -= 1
        while quotas.sum() < self.keypoint_budget:
            quotas[int(np.argmax(coverage - quotas / max(self.keypoint_budget, 1)))] += 1

        _, gh, gw, _ = features.shape
        keypoints: list[Keypoint] = []
        for entity, quota in zip(ids, quotas):
            visible_counts = np.asarray([(identities[f] == entity).sum() for f in range(len(features))])
            frame = int(np.argmax(visible_counts))
            yx = np.argwhere(identities[frame] == entity)
            selected = _fps(yx[:, ::-1].astype(float), int(quota))
            width, height = patches.image_sizes[frame]
            for y, x in yx[selected]:
                px = ((x + 0.5) / gw * width, (y + 0.5) / gh * height)
                keypoints.append(Keypoint(px, int(entity), frame, features[frame, y, x].copy()))
        return keypoints


def movement_mask(
    traces: np.ndarray,
    visible: np.ndarray | None = None,
    threshold_px: float = 40.0,
    depth_weight: float = 0.0,
) -> np.ndarray:
    """μ0 movement filter using maximum pairwise trace diameter.

    `traces` can be [P,T,2] projected pixels or [P,T,3] screen-aligned xyz.
    Depth can be downweighted so image-plane motion dominates.
    """
    values = np.asarray(traces, dtype=float).copy()
    if values.shape[-1] == 3:
        values[..., 2] *= depth_weight
    if visible is None:
        visible = np.ones(values.shape[:2], dtype=bool)
    moving = np.zeros(values.shape[0], dtype=bool)
    for p in range(values.shape[0]):
        valid = values[p, visible[p]]
        if len(valid) > 1:
            diameter = np.sqrt(((valid[:, None] - valid[None, :]) ** 2).sum(-1)).max()
            moving[p] = diameter > threshold_px
    return moving

