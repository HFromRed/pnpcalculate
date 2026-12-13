"""Render and measure a stationary calibration board in a virtual pinhole camera."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_M = .025
WIDTH, HEIGHT = 960, 640
K = np.array([[800., 0, 480], [0, 820., 320], [0, 0, 1]])
T = np.array([-.1, -.065, .64])


def inner_points():
    xy = np.indices(PATTERN).T.reshape(-1, 2) * SQUARE_M
    return np.column_stack((xy, np.zeros(len(xy))))


def rotation(roll, pitch, yaw):
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll), active rotations in radians."""
    rx, ry, rz = (cv2.Rodrigues(np.eye(3)[i] * angle)[0]
                  for i, angle in enumerate((roll, pitch, yaw)))
    return rz @ ry @ rx


def quaternion(R):
    """Convert rotation matrix to unit quaternion in (w,x,y,z) order."""
    axis_angle, _ = cv2.Rodrigues(R)
    theta = np.linalg.norm(axis_angle)
    if theta < 1e-12:
        return np.array([1., 0, 0, 0])
    return np.r_[np.cos(theta / 2), axis_angle.ravel() * np.sin(theta / 2) / theta]


def transform(points, R, t):
    return np.asarray(points) @ R.T + t


def project(points, R, t, K):
    camera = transform(points, R, t)
    if np.any(camera[:, 2] <= 0):
        raise ValueError("Points must lie in front of the camera")
    homogeneous = camera @ K.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def render(R):
    # Supersampling preserves subpixel edge locations after downsampling.
    scale = 4
    gray = np.full((HEIGHT * scale, WIDTH * scale), 170, np.uint8)
    for y in range(-1, PATTERN[1]):
        for x in range(-1, PATTERN[0]):
            square = np.float64([[x,y,0], [x+1,y,0], [x+1,y+1,0], [x,y+1,0]]) * SQUARE_M
            polygon = np.rint(project(square, R, T, K) * scale).astype(np.int32)
            cv2.fillConvexPoly(gray, polygon, 245 if (x+y) % 2 else 20)
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def measure(gray, points):
    ok, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not ok:
        raise ValueError("Inner corner grid not detected")
    pixels = corners.reshape(-1, 2)
    # Fixture mounting convention: board +x points to image right.
    if pixels[0, 0] > pixels[PATTERN[0]-1, 0]:
        pixels = pixels[::-1].copy()
    ok, rvec, tvec = cv2.solvePnP(points, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("Pose estimation failed")
    estimated_R = cv2.Rodrigues(rvec)[0]
    residual = project(points, estimated_R, tvec.ravel(), K) - pixels
    return pixels, estimated_R, tvec.ravel(), residual


def run(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    R = rotation(*np.deg2rad([12, -18, 8]))
    points = inner_points()
    gray = render(R)
    pixels, estimated_R, estimated_t, residual = measure(gray, points)
    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawChessboardCorners(annotated, PATTERN, pixels.reshape(-1,1,2), True)
    for name, img in (("board.png", gray), ("corners.png", annotated)):
        if not cv2.imwrite(str(out / name), img):
            raise OSError(name)
    angular_error = cv2.Rodrigues(estimated_R @ R.T)[0]
    metrics = dict(inner_corners=len(pixels), intrinsics=K.tolist(),
                   square_m=SQUARE_M, image_px=[WIDTH, HEIGHT],
                   board_to_camera_R=R.tolist(), board_to_camera_t_m=T.tolist(),
                   estimated_t_m=estimated_t.tolist(), estimated_R=estimated_R.tolist(),
                   quaternion_wxyz=quaternion(R).tolist(),
                   translation_error_mm=float(1000*np.linalg.norm(estimated_t-T)),
                   rotation_error_deg=float(np.rad2deg(np.linalg.norm(angular_error))),
                   reprojection_rms_px=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
                   max_error_px=float(np.max(np.linalg.norm(residual, axis=1))))
    fig = plt.figure(figsize=(7.5,4.3), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    pc = transform(points, R, T)
    ax.scatter(*pc.T, s=9, c="#087e85")
    for idx in [0,8,45,53]:
        ax.plot(*np.vstack((np.zeros(3),pc[idx])).T, color="#677a8b", linewidth=.8)
    for i, color in enumerate(["#ae4c39","#2d7d52","#305196"]):
        ax.quiver(*T, *R[:,i], length=.09, color=color)
        ax.text(*(T + .1*R[:,i]), "XYZ"[i], color=color)
    ax.set(xlabel="Camera X (m)", ylabel="Camera Y (m)", zlabel="Camera Z (m)")
    ax.set_box_aspect((.32,.30,.70))
    ax.set_title("Synthetic board in camera coordinates")
    fig.savefig(out / "coordinates.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.1), constrained_layout=True)
    ax.scatter(*pixels.T, c=np.linalg.norm(residual,axis=1), cmap="viridis")
    ax.quiver(*pixels.T, *(residual*35).T, angles="xy", scale_units="xy", scale=1, color="#a63e31")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set(xlabel="u (px)", ylabel="v (px)", title="Detected grid and reprojection residuals (arrows scaled 35x)")
    fig.savefig(out / "residuals.png", dpi=150)
    plt.close(fig)
    (out / "measurement.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    print(json.dumps(run(parser.parse_args().out), indent=2))
