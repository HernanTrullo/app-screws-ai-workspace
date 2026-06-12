"""
Pardos-Gotor Subproblems for Inverse Kinematics using Screw Theory

This module implements the canonical Pardos-Gotor subproblems (PG1-PG8) for solving
inverse kinematics problems involving translation and rotation using screw theory.

Author: Hernan Trullo
License: GNU Lesser General Public License v3.0
Date: November 2025
"""

import numpy as np
from typing import Tuple, Optional
from .screws_utils import intersect_lines_3d, joint2twist
from .paden_kahan import paden_kahan_one


def pardos_gotor_one(x1: np.ndarray, pp: np.ndarray, pk: np.ndarray) -> float:
    """
    PG1: Pure translation along a screw axis.
    
    Find the translation parameter t1 such that point pp moves to pk along
    the translation direction defined by twist x1.
    
    Parameters
    ----------
    x1 : np.ndarray, shape (6, 1)
        Twist vector [v; w] where v is translation direction, w is zero
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    float
        Translation parameter t1
    
    Examples
    --------
    >>> x1 = np.array([[1, 0, 0, 0, 0, 0]]).T  # Translation along x-axis
    >>> pp = np.array([0, 0, 0])
    >>> pk = np.array([2.5, 0, 0])
    >>> t1 = pardos_gotor_one(x1, pp, pk)
    >>> print(f"Translation: {t1:.3f}")
    Translation: 2.500
    """
    v1 = x1[0:3, 0]
    return np.dot(v1, pk - pp)


def pardos_gotor_two(x1: np.ndarray, x2: np.ndarray, pp: np.ndarray, pk: np.ndarray) -> list:
    """
    PG2: Two consecutive translations.
    
    Find translation parameters t1 and t2 such that point pp moves to pk
    through two consecutive translations defined by twists x1 and x2.
    
    Parameters
    ----------
    x1, x2 : np.ndarray, shape (6,) or (6, 1)
        Twist vectors for translation axes
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    list of float
        [t1, t2] translation parameters
    
    Notes
    -----
    This solves the system by finding the intersection point pc of the two
    translation lines, then computing the distances along each direction.
    """
    v1 = x1[:3].flatten() if x1.ndim == 2 else x1[:3]
    v2 = x2[:3].flatten() if x2.ndim == 2 else x2[:3]
    
    # Find intersection point of the two translation lines
    pc = intersect_lines_3d(np.column_stack((v1, v2)), np.column_stack((pk, pp)))
    
    if np.linalg.norm(pc) == np.inf:
        # Lines are parallel or skew - no unique solution
        t11 = 0
        t21 = 0
    else:
        t21 = np.dot(v2, pc - pp)
        t11 = np.dot(v1, pk - pc)
    
    return [t11, t21]


def pardos_gotor_three(x1: np.ndarray, pp: np.ndarray, pk: np.ndarray, de: float) -> np.ndarray:
    """
    PG3: Translation with distance constraint.
    
    Find translation parameters t1 such that the line defined by pp and direction x1
    intersects a sphere centered at pk with radius de.
    
    Parameters
    ----------
    x1 : np.ndarray, shape (6, 1)
        Twist vector defining translation direction
    pp : np.ndarray, shape (3,)
        Start point of the line
    pk : np.ndarray, shape (3,)
        Center of the sphere
    de : float
        Radius of the sphere
    
    Returns
    -------
    np.ndarray, shape (2,)
        Two possible solutions [t1_plus, t1_minus] for the translation parameter
    
    Examples
    --------
    >>> x1 = np.array([[1, 0, 0, 0, 0, 0]]).T
    >>> pp = np.array([0, 0, 0])
    >>> pk = np.array([5, 0, 0])
    >>> de = 2.0
    >>> t = pardos_gotor_three(x1, pp, pk, de)
    >>> # Solutions: t1=3.0 and t1=7.0
    """
    v1 = x1[:3, 0]
    kmp = pk - pp
    kmpp = np.dot(v1, kmp)
    
    # Base solution (projection)
    t11 = kmpp
    t12 = kmpp
    
    # Compute discriminant for sphere intersection
    root = np.real(kmpp**2 - np.linalg.norm(kmp)**2 + de**2)
    
    if root > 0:
        sqrt_root = np.sqrt(root)
        t11 += sqrt_root
        t12 -= sqrt_root
    
    return np.array([t11, t12])


def pardos_gotor_four(x1: np.ndarray, x2: np.ndarray, pp: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """
    PG4: Two consecutive rotations with parallel axes.
    
    Find rotation angles theta1 and theta2 for two parallel rotation axes
    that move point pp to pk.
    
    Parameters
    ----------
    x1 : np.ndarray, shape (6,) or (6, 1)
        Twist for the second rotation (applied last) [v1; w1]
    x2 : np.ndarray, shape (6,) or (6, 1)
        Twist for the first rotation (applied first) [v2; w2]
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    np.ndarray, shape (2, 2)
        Two solution pairs [[theta1_a, theta2_a], [theta1_b, theta2_b]]
    
    Raises
    ------
    ValueError
        If the rotation axes are not parallel
    
    Notes
    -----
    This problem involves finding the intersection of two circles in 3D space,
    one around each rotation axis. The axes must be parallel.
    """
    # Extract components
    v1 = x1[:3].flatten() if x1.ndim == 2 else x1[:3]
    w1 = x1[3:].flatten() if x1.ndim == 2 else x1[3:]
    v2 = x2[:3].flatten() if x2.ndim == 2 else x2[:3]
    w2 = x2[3:].flatten() if x2.ndim == 2 else x2[3:]
    
    # Check if axes are parallel
    if not np.allclose(np.cross(w1, w2), [0, 0, 0], atol=1e-6):
        raise ValueError("PG4 requires parallel rotation axes")
    
    # Compute points on the rotation axes
    r1 = np.cross(w1, v1) / np.linalg.norm(w1)**2
    r2 = np.cross(w2, v2) / np.linalg.norm(w2)**2
    
    # Project pk onto plane perpendicular to w1
    v = pk - r1
    vw1 = np.outer(w1, w1) @ v
    vp = v - vw1
    nvp = np.linalg.norm(vp)
    c1 = r1 + vw1  # Center of circle 1
    
    # Project pp onto plane perpendicular to w2
    u = pp - r2
    uw2 = np.outer(w2, w2) @ u
    up = u - uw2
    nup = np.linalg.norm(up)
    c2 = r2 + uw2  # Center of circle 2
    
    # Find intersection of the two circles
    c2c1 = c2 - c1
    nc2c1 = np.linalg.norm(c2c1)
    
    if nc2c1 < 1e-10:
        # Centers coincide - infinite solutions, use simple case
        pc = c1 + nvp * (vp / nvp)
        pd = pc
    else:
        wa = c2c1 / nc2c1
        wh = np.cross(w1, wa)
        
        # Check if circles intersect
        if nc2c1 >= (nvp + nup) or nvp >= (nc2c1 + nup) or nup >= (nc2c1 + nvp):
            # No intersection - use closest point
            a = nvp
            pc = c1 + a * wa
            pd = pc
        else:
            # Two intersection points
            a = (nc2c1**2 - nup**2 + nvp**2) / (2 * nc2c1)
            h = np.sqrt(abs(nvp**2 - a**2))
            pc = c1 + a * wa + h * wh
            pd = c1 + a * wa - h * wh
    
    # Compute orthogonal projections for PK1 solutions
    m1 = pc - r1
    m1p = m1 - (np.outer(w1, w1) @ m1)
    n1 = pd - r1
    n1p = n1 - (np.outer(w1, w1) @ n1)
    
    m2 = pc - r2
    m2p = m2 - (np.outer(w2, w2) @ m2)
    n2 = pd - r2
    n2p = n2 - (np.outer(w2, w2) @ n2)
    
    # Compute angles using atan2
    t11 = np.arctan2(np.real(np.dot(w1, np.cross(m1p, vp))), np.real(np.dot(m1p, vp)))
    t12 = np.arctan2(np.real(np.dot(w1, np.cross(n1p, vp))), np.real(np.dot(n1p, vp)))
    t21 = np.arctan2(np.real(np.dot(w2, np.cross(up, m2p))), np.real(np.dot(up, m2p)))
    t22 = np.arctan2(np.real(np.dot(w2, np.cross(up, n2p))), np.real(np.dot(up, n2p)))
    
    return np.array([[t11, t21], [t12, t22]])


def pardos_gotor_five(x1: np.ndarray, pp: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """
    PG5: Pure rotation around a single axis.
    
    Find rotation angle theta1 to rotate point pp to pk around the axis
    defined by twist x1.
    
    Parameters
    ----------
    x1 : np.ndarray, shape (6, 1)
        Twist vector [v; w] where w defines rotation axis
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    np.ndarray, shape (2,)
        Two solutions [theta_cw, theta_ccw] for the rotation angle
    
    Notes
    -----
    This is equivalent to Paden-Kahan subproblem 1, but returns both
    clockwise and counter-clockwise solutions.
    """
    v1 = x1[0:3, 0]
    w1 = x1[3:, 0]
    
    # Compute point on the rotation axis
    r1 = np.cross(w1, v1) / (np.linalg.norm(w1) ** 2)
    
    # Project pp and pk onto plane perpendicular to w1
    u = pp - r1
    up = u - np.dot(w1, np.dot(w1, u))
    
    v = pk - r1
    vp = v - np.dot(w1, np.dot(w1, v))
    
    # Compute theta using atan2
    theta11 = np.arctan2(np.dot(w1, np.cross(up, vp)), np.dot(up, vp))
    theta12 = -np.sign(theta11) * (np.pi - np.abs(theta11))
    
    return np.array([theta11, theta12])


def pardos_gotor_six(x1: np.ndarray, x2: np.ndarray, pp: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """
    PG6: Two consecutive rotations with skew axes.
    
    Find rotation angles theta1 and theta2 for two skew (non-parallel,
    non-intersecting) rotation axes that move point pp to pk.
    
    Parameters
    ----------
    x1 : np.ndarray, shape (6,) or (6, 1)
        Twist for the second rotation (applied last)
    x2 : np.ndarray, shape (6,) or (6, 1)
        Twist for the first rotation (applied first)
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    np.ndarray, shape (2, 2)
        Two solution pairs [[theta1_a, theta2_a], [theta1_b, theta2_b]]
    
    Notes
    -----
    This problem finds the intersection of the line between the two axes
    with circles around each axis. It uses PG3 internally.
    """
    # Extract components
    v1 = x1[:3].flatten() if x1.ndim == 2 else x1[:3]
    w1 = x1[3:].flatten() if x1.ndim == 2 else x1[3:]
    v2 = x2[:3].flatten() if x2.ndim == 2 else x2[:3]
    w2 = x2[3:].flatten() if x2.ndim == 2 else x2[3:]
    
    # Compute points on rotation axes
    r1 = np.cross(w1, v1) / np.linalg.norm(w1)**2
    r2 = np.cross(w2, v2) / np.linalg.norm(w2)**2
    
    # Project pk onto plane perpendicular to w1
    v = pk - r1
    vw1 = w1 * (w1 @ v)
    vp1 = v - vw1
    nvp = np.linalg.norm(vp1)
    o1 = r1 + vw1
    
    # Project pp onto plane perpendicular to w2
    u = pp - r2
    uw2 = w2 * (w2 @ u)
    up2 = u - uw2
    nup = np.linalg.norm(up2)
    o2 = r2 + uw2
    
    # Define planes in normal form
    d1 = w1 @ o1
    d2 = w2 @ o2
    
    # Line of intersection between the planes
    v3 = np.cross(w1, w2)
    w12 = w1 @ w2
    
    if abs(1 - w12**2) < 1e-10:
        # Parallel planes - no unique solution
        r3 = o1
    else:
        r3 = (w1 * (d1 - d2 * w12) + w2 * (d2 - d1 * w12)) / (1 - w12**2)
    
    # Create twist for the intersection line
    x3 = np.vstack((v3.reshape(3, 1), np.zeros((3, 1))))
    
    # Find intersection points using PG3
    thv = pardos_gotor_three(x3, r3, o1, nvp)
    thu = pardos_gotor_three(x3, r3, o2, nup)
    
    # Compute intersection points on the line
    pc1 = r3 + thv[0] * v3
    pd1 = r3 + thv[1] * v3
    pc2 = r3 + thu[0] * v3
    pd2 = r3 + thu[1] * v3
    
    # Apply PK1 approach to find angles
    m1 = pc1 - r1
    mp1 = m1 - w1 * (w1 @ m1)
    n1 = pd1 - r1
    np1 = n1 - w1 * (w1 @ n1)
    
    m2 = pc2 - r2
    mp2 = m2 - w2 * (w2 @ m2)
    n2 = pd2 - r2
    np2 = n2 - w2 * (w2 @ n2)
    
    # Compute angles
    t1c = np.arctan2(np.real(w1 @ np.cross(mp1, vp1)), np.real(mp1 @ vp1))
    t1d = np.arctan2(np.real(w1 @ np.cross(np1, vp1)), np.real(np1 @ vp1))
    t2c = np.arctan2(np.real(w2 @ np.cross(up2, mp2)), np.real(up2 @ mp2))
    t2d = np.arctan2(np.real(w2 @ np.cross(up2, np2)), np.real(up2 @ np2))
    
    return np.array([[t1c, t2c], [t1d, t2d]])


def pardos_gotor_seven(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, 
                       pp: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """
    PG7: Three consecutive rotations - one skew axis and two parallel axes.
    
    Find rotation angles theta1, theta2, theta3 for three rotation axes where
    x1 is skew to x2 and x3, and x2 is parallel to x3.
    
    Parameters
    ----------
    x1, x2, x3 : np.ndarray, shape (6,) or (6, 1)
        Twist vectors for each rotation axis
    pp : np.ndarray, shape (3,)
        Initial point position
    pk : np.ndarray, shape (3,)
        Target point position
    
    Returns
    -------
    np.ndarray, shape (4, 3)
        Four solution sets [[theta1, theta2, theta3], ...]
    
    Notes
    -----
    This is used in robots like the R700 with 3R configuration.
    Combines PG4 for the parallel axes and geometric constraints for x1.
    """
    # Extract components
    v1 = x1[:3].flatten() if x1.ndim == 2 else x1[:3]
    w1 = x1[3:].flatten() if x1.ndim == 2 else x1[3:]
    v3 = x3[:3].flatten() if x3.ndim == 2 else x3[:3]
    w3 = x3[3:].flatten() if x3.ndim == 2 else x3[3:]
    
    # Compute points on rotation axes
    r1 = np.cross(w1, v1) / np.linalg.norm(w1)**2
    r3 = np.cross(w3, v3) / np.linalg.norm(w3)**2
    
    # Project pk onto plane perpendicular to w1
    v = pk - r1
    vw1 = np.outer(w1, w1) @ v
    vp1 = v - vw1
    nvp = np.linalg.norm(vp1)
    o1 = r1 + vw1
    
    # Project pp onto plane perpendicular to w3
    u = pp - r3
    uw3 = np.outer(w3, w3) @ u
    up3 = u - uw3
    nup = np.linalg.norm(up3)
    o3 = r3 + uw3
    
    # Define planes in normal form
    d1 = w1 @ o1
    d3 = w3 @ o3
    
    # Line of intersection between planes
    v4 = np.cross(w1, w3)
    w13 = w1 @ w3
    
    if abs(1 - w13**2) < 1e-10:
        r4 = o1
    else:
        r4 = (w1 * (d1 - d3 * w13) + w3 * (d3 - d1 * w13)) / (1 - w13**2)
    
    # Create twist for the intersection line
    x4 = np.concatenate([v4, np.zeros(3)]).reshape(-1, 1)
    
    # Find intersection points using PG3
    t4 = pardos_gotor_three(x4, r4, o1, nvp)
    pc = r4 + t4[0] * v4
    pd = r4 + t4[1] * v4
    
    # Use PK1 to find theta1 (two solutions)
    m1 = pc - r1
    mp1 = m1 - (np.outer(w1, w1) @ m1)
    n1 = pd - r1
    np1 = n1 - (np.outer(w1, w1) @ n1)
    
    t1ck = np.arctan2(np.real(w1 @ np.cross(mp1, vp1)), np.real(mp1 @ vp1))
    t1dk = np.arctan2(np.real(w1 @ np.cross(np1, vp1)), np.real(np1 @ vp1))
    
    # Use PG4 to solve for theta2 and theta3 (each with 2 solutions)
    t23c = pardos_gotor_four(x2, x3, pp, pc)  # shape (2, 2)
    t23d = pardos_gotor_four(x2, x3, pp, pd)
    
    # Construct final solution matrix
    The123 = np.array([
        [t1ck, t23c[0, 0], t23c[0, 1]],
        [t1ck, t23c[1, 0], t23c[1, 1]],
        [t1dk, t23d[0, 0], t23d[0, 1]],
        [t1dk, t23d[1, 0], t23d[1, 1]]
    ])
    
    return The123


def pardos_gotor_eight(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray,
                       Hp: np.ndarray, Hk: np.ndarray) -> np.ndarray:
    """
    PG8: three consecutive parallel revolute joints using screw theory.

    This is the canonicalized version of the legacy UR5 subproblem. It solves
    theta1, theta2 and theta3 such that the pose Hp is moved toward Hk by three
    parallel revolute screws.
    """
    v3 = x3[0:3].flatten()
    w3 = x3[3:6].flatten()
    r3 = np.cross(w3, v3) / (np.linalg.norm(w3) ** 2)

    pp = Hp[0:3, 3]
    u = pp - r3
    o3p = r3 + np.outer(w3, w3) @ u

    pk = Hk[0:3, 3]
    o3ph = np.append(o3p, 1.0)
    o3kh = Hk @ np.linalg.inv(Hp) @ o3ph
    o3k = o3kh[0:3]

    t12 = pardos_gotor_four(x1, x2, o3p, o3k)
    x3k = joint2twist(w3, o3k, 'rot')
    ppk = o3k + (pp - o3p)
    t123 = paden_kahan_one(x3k, ppk, pk)

    t31 = t123 - t12[0, 0] - t12[0, 1]
    t32 = t123 - t12[1, 0] - t12[1, 1]

    return np.array([
        [t12[0, 0], t12[0, 1], t31],
        [t12[1, 0], t12[1, 1], t32],
    ])


__all__ = [
    'pardos_gotor_one',
    'pardos_gotor_two',
    'pardos_gotor_three',
    'pardos_gotor_four',
    'pardos_gotor_five',
    'pardos_gotor_six',
    'pardos_gotor_seven',
    'pardos_gotor_eight',
]
