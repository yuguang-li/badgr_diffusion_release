"""Align matched floor coordinates with two-point RANSAC."""

# FMA localization metrics by Manjunath Narayana, Zillow Group (2021).
# manjun@zillowgroup.com
import math
import random
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


# Credit : Willhu from HorizonNet/inference_all_floor_pairs.py
def angle_between_vectors2(vector1, vector2):
    """Return the clockwise angle from vector1 to vector2 in radians."""
    init_angle = -math.atan2(np.linalg.det([vector1, vector2]), np.dot(vector1, vector2))
    rotation_angle = np.mod(init_angle + 2 * np.pi, 2 * np.pi)

    return rotation_angle


# Credit : Willhu from HorizonNet/inference_all_floor_pairs.py
# TODO - Scale parameter that is returned does not pass unit tests.
# It is not important currently, but this implementation needs to be revisited
# if scale becomes an issue later
def two_point_alignment(input_pts, target_pts, keep_scale_fixed=False):
    """Fit a rotation, translation and optional scale to two pairs of points."""
    # Construct vectors from two points
    input_vector = input_pts[1, :] - input_pts[0, :]
    target_vector = target_pts[1, :] - target_pts[0, :]

    scale = 1 if keep_scale_fixed else np.linalg.norm(target_vector) / np.linalg.norm(input_vector)

    # Get angle between point vectors and construct rotation matrix
    rotation_angle = angle_between_vectors2(input_vector, target_vector)
    rotation_matrix = np.array(
        [
            [np.cos(rotation_angle), -np.sin(rotation_angle)],
            [np.sin(rotation_angle), np.cos(rotation_angle)],
        ]
    )

    # Get translation
    translation = target_pts[0, :] - input_pts[0, :].dot(rotation_matrix) * scale
    return rotation_matrix, translation, scale


def compute_num_inliers(src_points, tgt_points, inlier_distance_threshold, matching_method="hungarian"):
    """Count matches below the distance threshold after pairing the points."""
    distance_matrix = cdist(src_points, tgt_points)
    if matching_method == "hungarian":
        matching_src_indexes, matching_tgt_indexes = linear_sum_assignment(distance_matrix)
        matched_distances = distance_matrix[matching_src_indexes, matching_tgt_indexes]
        inliers = matched_distances < inlier_distance_threshold
    else:
        min_distance_from_tgt_to_any_src_point = np.min(distance_matrix, 0)
        inliers = min_distance_from_tgt_to_any_src_point < inlier_distance_threshold
    return sum(inliers)


def ransac_2d_points_with_matches(
    src: np.ndarray,
    tgt: np.ndarray,
    matches: List[Tuple[int, int]],
    num_iterations: int,
    inlier_distance_threshold: float = 0.05,
    min_matches_for_good_model: int = 0,
    keep_scale_fixed=True,
):
    """Fit a target-to-source transform and return the model with the most inliers."""
    if src.shape[0] < 2 or tgt.shape[0] < 2:
        return {"translation": None, "rotation": None, "scale": None, "num_inliers": None}
    random.seed(0)
    # Best model
    best_rotation = None
    best_scale = None
    best_translation = None
    best_num_inliers = 0

    src_points = np.array([[0.0, 0.0], [0.0, 0.0]])
    tgt_points = np.array([[0.0, 0.0], [0.0, 0.0]])

    for _ in range(0, num_iterations):
        # Generate 2 random points from src and 2 from tgt.
        # Assume these are matches, compute transform, and check for inliers
        match_1_index = random.randint(0, len(matches) - 1)
        match_2_index = random.randint(0, len(matches) - 1)

        src_point_1_index = matches[match_1_index][0]
        src_point_2_index = matches[match_2_index][0]
        if src_point_1_index == src_point_2_index:
            continue
        tgt_point_1_index = matches[match_1_index][1]
        tgt_point_2_index = matches[match_2_index][1]
        if tgt_point_1_index == tgt_point_2_index:
            continue
        src_points[0, :] = src[src_point_1_index, :]
        src_points[1, :] = src[src_point_2_index, :]
        tgt_points[0, :] = tgt[tgt_point_1_index, :]
        tgt_points[1, :] = tgt[tgt_point_2_index, :]
        if np.linalg.norm(tgt_points[0, :] - tgt_points[1, :]) == 0:
            continue
        if np.linalg.norm(src_points[0, :] - src_points[1, :]) == 0:
            continue
        (rotation, translation, scale) = two_point_alignment(tgt_points, src_points, keep_scale_fixed)
        ransac_result = {"translation": translation, "rotation": rotation, "scale": scale}
        transformed_tgt = transform_points_by_ransac_result(tgt, ransac_result)
        try:
            num_inliers = compute_num_inliers(
                src, transformed_tgt, inlier_distance_threshold, matching_method="hungarian"
            )
        except Exception:
            num_inliers = 0
        if num_inliers > min_matches_for_good_model and num_inliers > best_num_inliers:
            best_num_inliers = num_inliers
            best_translation = translation
            best_rotation = rotation
            best_scale = scale

    return {
        "translation": best_translation,
        "rotation": best_rotation,
        "scale": best_scale,
        "num_inliers": best_num_inliers,
    }


def transform_points_by_ransac_result(points: np.ndarray, ransac_result: dict):
    """Apply the fitted scale, rotation and translation to a row of points or a batch."""
    return (points * ransac_result["scale"]).dot(ransac_result["rotation"]) + ransac_result["translation"]
