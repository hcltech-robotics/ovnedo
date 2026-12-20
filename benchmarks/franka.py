"""Recover the three-grasp motion from NeDO's Franka collider sequence.

Rigid fitting recovers joint angles, gripper opening and fingertip geometry
from sampled link vertices. A bounded IK pass preserves the hand path when
the base moves to accommodate the Panda's fourth-joint limit.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

HZ = 300
DT = 1 / HZ
SOURCE_BASE = np.array([-0.5, -0.5, 0.0])
BASE = np.array([-0.51, -0.40, 0.0])
RAISE = 0.04
TABLE = 0.20 + RAISE
END_HOLD = 2.0
LINKS = [f"panda_link{i}" for i in range(8)] + ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
DOFS = [f"panda_joint{i + 1}" for i in range(7)] + ["panda_finger_joint1", "panda_finger_joint2"]

# The first nine components are the robot base, seven links, and palm.
# The remaining 10 boxes are four per finger, the table and the floor.
START = (0, 102, 254, 406, 558, 710, 862, 964, 1066, 1168, 1200, 1232, 1240, 1248)
# Newton example_cloth_franka.create_articulation initial pose, radians.
INITIAL = np.array([0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307, 0.0])
AXES = np.array([0, -1, 1, 1, -1, 1, 1])
OFFSETS = np.array(
    [
        [0, 0, 0.333],
        [0, 0, 0],
        [0, -0.316, 0],
        [0.0825, 0, 0],
        [-0.0825, 0.384, 0],
        [0, 0, 0],
        [0.088, 0, 0],
    ]
)
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
TWIST = Rotation.from_euler("x", (AXES * np.pi / 2)[:, None]).as_matrix()
PALM = Rotation.from_euler("z", -np.pi / 4).as_matrix()


def world(vertices):
    """NeDO Y-up to Isaac Z-up. Preserve handedness."""
    a = vertices[..., [0, 2, 1]].copy(order="C")
    a[..., 1] *= -1
    return a


def _chain(q, base=BASE):
    n = len(q)
    rot = np.broadcast_to(np.eye(3), (n, 3, 3))
    pos = np.broadcast_to(base, (n, 3))
    origins, axes = [], []
    rz = np.zeros((n, 7, 3, 3))
    rz[:, :, 0, 0] = rz[:, :, 1, 1] = np.cos(q)
    rz[:, :, 1, 0] = np.sin(q)
    rz[:, :, 0, 1] = -rz[:, :, 1, 0]
    rz[:, :, 2, 2] = 1.0
    for j in range(7):
        pos = pos + rot @ OFFSETS[j]
        rot = rot @ TWIST[j] @ rz[:, j]
        origins.append(pos)
        axes.append(rot[:, :, 2])
    hand = pos + rot @ np.array([0, 0, 0.107])
    z = np.stack(axes, 1)
    jac_t = np.concatenate([np.cross(z, hand[:, None] - np.stack(origins, 1)), 0.15 * z], axis=2)
    return hand, rot @ PALM, jac_t


def _fit_joints(v):
    rot = np.broadcast_to(np.eye(3), (len(v), 3, 3))
    q = []
    for i in range(7):
        link = v[:, START[i + 1] : START[i + 2]]
        centered = link - link.mean(1, keepdims=True)
        left, _, right = np.linalg.svd(centered.transpose(0, 2, 1) @ centered[0])
        rot = rot @ TWIST[i]
        local = rot.transpose(0, 2, 1) @ left @ right @ rot[0]
        if np.max(abs(local[:, :2, 2])) > 1e-4:
            raise ValueError(f"Unexpected revolute axis for link {i + 1}")
        angle = np.unwrap(np.arctan2(local[:, 1, 0], local[:, 0, 0])) + INITIAL[i]
        q.append(angle)
        rot = rot @ Rotation.from_euler("z", angle[:, None]).as_matrix()
    return np.stack(q, axis=1)


def _retarget(seed, target_p, target_r):
    # Solve all keyframes in parallel. The decreasing regularizer selects
    # nearby branches early, leaving the Cartesian residual dominant at convergence.
    x = seed.copy()
    lo, hi = LO + 0.01, HI - 0.01
    for k in range(50):
        p, r, jt = _chain(x)
        dr = Rotation.from_matrix(target_r @ r.transpose(0, 2, 1)).as_rotvec()
        error = np.column_stack([target_p - p, 0.15 * dr])
        reg = max(0.05 * (0.65 ** (k // 2)), 1e-5) ** 2
        beyond = (x < lo) | (x > hi)
        diag = (0.00005 + reg + 0.1 * beyond[:, None, :]) * np.eye(7)
        grad = np.einsum("bji,bi->bj", jt, error) + reg * (seed - x) + 0.1 * (np.clip(x, lo, hi) - x)
        dq = np.linalg.solve(jt @ jt.transpose(0, 2, 1) + diag, grad[:, :, None])[:, :, 0]
        x += dq / np.maximum(1, abs(dq).max(1, keepdims=True) / 0.18)
    p, r, _ = _chain(x)
    if (
        (x < LO).any()
        or (x > HI).any()
        or np.max(abs(p - target_p)) > 2e-5
        or np.max(abs(r - target_r)) > 1e-4
    ):
        raise ValueError("Franka IK failed to preserve hand keyframes within joint limits")
    return x


@dataclass(frozen=True)
class Box:
    """Oriented box in the named rigid link frame, or world if link is empty."""

    link: str
    center: np.ndarray
    half: np.ndarray
    xyzw: np.ndarray


def _box(points, link=""):
    basis = (points[[4, 2, 1]] - points[0]).T
    lengths = np.linalg.norm(basis, axis=0)
    basis /= lengths[None, :]
    if np.linalg.det(basis) < 0:
        basis[:, 0] *= -1
    if np.max(abs(basis.T @ basis - np.eye(3))) > 1e-4:
        raise ValueError("Collider is not a rectangular box")
    return Box(link, points.mean(0), 0.5 * lengths, Rotation.from_matrix(basis).as_quat())


@dataclass
class Fold:
    vertices: np.ndarray
    triangles: np.ndarray
    boxes: list[Box]
    joints: np.ndarray
    velocities: np.ndarray
    source_times: np.ndarray

    @property
    def steps(self):
        return len(self.joints) - 1


def _window(t, a, b, c, d):
    u = np.interp(t, [a, b, c, d], [0.0, 1.0, 1.0, 0.0])
    return u * u * (3.0 - 2.0 * u)


def load_fold(folder: Path) -> Fold:
    with np.load(folder / "garment.npz") as g, np.load(folder / "body.npz") as b:
        vertices = world(g["cloth_positions"])
        if not np.array_equal(g["rest"], g["cloth_positions"]) or g["cloth_velocities"].any():
            raise ValueError("This fixture requires an initially stationary shirt at rest")
        vertices[:, 2] += RAISE
        tri = g["triangles"].copy()
        v = world(b["vertices"].astype(np.float64))
        times = b["timestamps"].copy()
    if v.shape[1:] != (START[-1], 3) or not np.all(np.diff(times) > 0) or times[0] != 0:
        raise ValueError("Expected the NeDO Franka motion fixture")
    q = _fit_joints(v)
    hand, rot, _ = _chain(q, SOURCE_BASE)
    fingers = ((v[:, START[9] : START[11]] - hand[:, None]) @ rot).reshape(len(v), 2, 32, 3)
    fingers[..., 2] -= 0.0584
    residual = fingers - fingers[0]
    opening = residual[..., 1].mean(2)
    residual[..., 1] -= opening[..., None]
    if np.max(abs(residual)) > 2e-5:
        raise ValueError("Finger reconstruction failed")
    boxes = [_box(pts, LINKS[9 + i]) for i in range(2) for pts in fingers[0, i].reshape(4, 8, 3)]
    boxes += [
        Box(
            "",
            np.array([0.0, -0.5, TABLE / 2]),
            np.array([0.4, 0.4, TABLE / 2]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        ),
        Box("", np.array([0.0, -0.3, -0.01]), np.array([1.2, 1.2, 0.01]), np.array([0.0, 0.0, 0.0, 1.0])),
    ]
    # Match the palm as well. The garment can brush the hand just above
    # the fingers. Keep this shape identical across runs.
    boxes.append(
        Box(
            LINKS[8],
            np.array([0.0, 0.0, 0.020]),
            np.array([0.018, 0.100, 0.046]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )
    )
    hand[:, 2] += RAISE
    # Move the pinches off the extreme edges of the sleeves, where a few
    # millimetres of settling variation can put a pad outside the garment.
    # This is an open-loop command, fixed identically for every solver.
    first = _window(times, 0.4, 2.0, 4.0, 5.8)
    second = _window(times, 10.7, 12.3, 15.25, 16.8)
    collar = _window(times, 21.0, 22.8, 25.2, 26.7)
    hand[:, 0] += -0.012 * first + 0.020 * second
    hand[:, 1] += 0.008 * collar
    hand[:, 2] += 0.002 * first + 0.001 * collar
    q = _retarget(q, hand, rot)
    q = np.column_stack([q, np.clip(opening[:, 0], 0, 0.04), np.clip(-opening[:, 1], 0, 0.04)])
    # Leave space for fabric between the contact skins.
    q[:, 7:] = np.maximum(q[:, 7:], 0.0045)
    # Stretch only intervals that exceed the USD drive speed budget. Small
    # Gaussian blend removes discontinuous velocities between sparse samples.
    limits = np.array([2.175] * 4 + [2.61] * 3 + [0.20] * 2)
    durations = np.maximum(np.diff(times), (abs(np.diff(q, axis=0)) / (0.90 * limits)).max(1))
    retimed = np.r_[0.0, np.cumsum(durations)]
    steps = int(np.ceil((retimed[-1] + END_HOLD) * HZ / 10)) * 10
    grid = np.arange(steps + 1) / HZ
    targets = np.column_stack([np.interp(grid, retimed, col) for col in q.T])
    targets = gaussian_filter1d(targets, 0.036 * HZ, axis=0, mode="nearest")
    velocity = np.gradient(targets, DT, axis=0)
    source = np.interp(grid, retimed, times) + np.maximum(0.0, grid - retimed[-1])
    return Fold(vertices, tri, boxes, targets.astype(np.float32), velocity.astype(np.float32), source)
