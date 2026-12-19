"""A small point-cloud renderer: perspective camera, z-buffer and eye-dome lighting.

render() returns an RGB array; it needs only numpy and never opens a window. Eye-dome lighting is
the shading of the paper's figures (CloudCompare's EDL): a pixel gets darker the further it lies
behind its neighbours, which outlines objects and brings out surface relief without normals.
"""

from typing import NamedTuple

import numpy as np

FOV = np.radians(50)  # horizontal field of view
NEAREST = 0.5  # points closer to the camera than this [m] are not drawn
MAX_SPLAT = 24  # pixels across the largest point footprint
EDL_RADIUS = 2  # pixels between a pixel and the neighbours it is shaded against
EDL_STRENGTH = 300.0  # how dark a pixel gets per unit of log depth it lies behind its neighbours
SKY_TOP, SKY_BOTTOM = np.array([0.07, 0.36, 0.55]), np.array([0.01, 0.08, 0.14])  # the paper's backdrop


class Camera(NamedTuple):
    eye: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray


def look_at(target, heading, elev, dist):
    """A camera dist metres from target, looking at it.

    The eye sits in direction heading (radians anticlockwise from world x) and elev degrees above
    the horizon, seen from the target. World z is up.
    """
    elev = np.radians(elev)
    eye = target + dist * np.array([np.cos(elev) * np.cos(heading), np.cos(elev) * np.sin(heading), np.sin(elev)])
    forward = (target - eye) / dist
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return Camera(eye, forward, right, np.cross(right, forward))


def focal_length(width):
    """Focal length in pixels for an image width pixels wide."""
    return 0.5 * width / np.tan(FOV / 2)


def project(points, camera, width, height):
    """Pixel column, row and depth of each point. Depth <= 0 means behind the camera."""
    rel = points - camera.eye
    depth = rel @ camera.forward
    focal = focal_length(width)
    safe = np.where(depth > 0.1, depth, np.inf)
    cols = width / 2 + focal * (rel @ camera.right) / safe
    rows = height / 2 - focal * (rel @ camera.up) / safe
    return cols, rows, depth


def render(points, colours, camera, voxel, width, height, background=None):
    """RGB image (height x width x 3) of the points, each drawn as large as its voxel looks, on the
    paper's backdrop or on a plain RGB background."""
    cols, rows, depth = project(points, camera, width, height)
    size = np.clip(np.round(focal_length(width) * voxel / np.maximum(depth, 1e-3)), 1, MAX_SPLAT).astype(int)
    seen = (depth > NEAREST) & (np.abs(cols - width / 2) < width / 2 + MAX_SPLAT)
    seen &= np.abs(rows - height / 2) < height / 2 + MAX_SPLAT
    cols, rows, depth, size, colours = (a[seen] for a in (cols, rows, depth, size, colours))

    pixel, pixel_depth, point = footprints(cols, rows, depth, size, width, height)
    nearest = nearest_per_pixel(pixel, pixel_depth)
    log_depth = np.full(width * height, np.nan)
    log_depth[pixel[nearest]] = np.log(pixel_depth[nearest])
    rgb = np.zeros((width * height, 3))
    rgb[pixel[nearest]] = colours[point[nearest]]

    log_depth = log_depth.reshape(height, width)
    rgb = rgb.reshape(height, width, 3)
    lit = rgb * eye_dome_shade(log_depth)[..., None]
    hit = ~np.isnan(log_depth)
    return np.where(hit[..., None], lit, backdrop(height) if background is None else background)


def footprints(cols, rows, depth, size, width, height):
    """Every pixel each point covers: a size x size square around it.

    Returns three flat arrays: the pixel index (row * width + col), the depth of the point there,
    and which point it is.
    """
    pixel, pixel_depth, point = [], [], []
    for s in np.unique(size):
        group = np.flatnonzero(size == s)
        left = np.floor(cols[group] - s / 2).astype(int)
        top = np.floor(rows[group] - s / 2).astype(int)
        for dr in range(s):
            for dc in range(s):
                c, r = left + dc, top + dr
                inside = (c >= 0) & (c < width) & (r >= 0) & (r < height)
                pixel.append(r[inside] * width + c[inside])
                pixel_depth.append(depth[group[inside]])
                point.append(group[inside])
    return np.concatenate(pixel), np.concatenate(pixel_depth), np.concatenate(point)


def nearest_per_pixel(pixel, pixel_depth):
    """For each covered pixel, the index of its nearest entry: the z-buffer."""
    order = np.lexsort((pixel_depth, pixel))
    first_of_each_pixel = np.unique(pixel[order], return_index=True)[1]
    return order[first_of_each_pixel]


def eye_dome_shade(log_depth):
    """Brightness factor in (0, 1] per pixel; empty pixels (NaN) neither shade nor get shaded."""
    r = EDL_RADIUS
    height, width = log_depth.shape
    padded = np.pad(log_depth, r, constant_values=np.nan)
    behind = np.zeros_like(log_depth)
    for dr, dc in ((-r, 0), (r, 0), (0, -r), (0, r), (-r, -r), (-r, r), (r, -r), (r, r)):
        neighbour = padded[r + dr:r + dr + height, r + dc:r + dc + width]
        behind += np.nan_to_num(np.maximum(log_depth - neighbour, 0))
    return np.exp(-EDL_STRENGTH * behind / 8)


def backdrop(height):
    """Blue at the top fading to near black at the bottom, as in the paper."""
    fade = np.linspace(0, 1, height)[:, None, None]
    return (1 - fade) * SKY_TOP + fade * SKY_BOTTOM
