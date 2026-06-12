"""
Inverse Kinematics Solvers for Robot Manipulators using Screw Theory

This module implements complete IK solvers for 5 different robot configurations
using Paden-Kahan and Pardos-Gotor subproblems.

Author: Hernan Trullo
License: GNU Lesser General Public License v3.0
Date: November 2025
"""

import numpy as np
from typing import Tuple, Optional
from .screws_utils import forward_kinematics_poe, expScrew
from .paden_kahan import paden_kahan_one, paden_kahan_two, paden_kahan_three
from .pardos_gotor import (
    pardos_gotor_one, pardos_gotor_three, pardos_gotor_four,
    pardos_gotor_five, pardos_gotor_seven, pardos_gotor_eight
)
from .robot_configs import get_robot_config


def ik_puma(H_target: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics for PUMA 6DOF robot (6R configuration).
    
    Uses Paden-Kahan subproblems:
    - PK3 for θ3 (distance constraint)
    - PK2 for θ1, θ2 (two rotations)
    - PK2 for θ4, θ5 (wrist rotations)
    - PK1 for θ6 (final orientation)
    
    Parameters
    ----------
    H_target : np.ndarray, shape (4, 4)
        Target end-effector pose (homogeneous transformation matrix)
    
    Returns
    -------
    np.ndarray, shape (8, 6)
        Eight possible joint configurations [θ1, θ2, θ3, θ4, θ5, θ6]
        Each row is a valid solution
    
    Examples
    --------
    >>> from core.toolbox.ScrewsTheory.scr import forward_kinematics_poe, ik_puma
    >>> config = get_robot_config('PUMA')
    >>> q = np.array([0.1, 0.2, 0.3, 0.1, 0.2, 0.3])
    >>> H_target = forward_kinematics_poe(np.vstack([config.twist, q])) @ config.hst0
    >>> solutions = ik_puma(H_target)
    >>> # Verify: at least one solution matches original q
    """
    config = get_robot_config('PUMA')
    twist = config.twist
    hst0 = config.hst0
    points = config.characteristic_points
    
    po = points['po']
    pk = points['pk']
    pf = points['pf']
    
    n = 6
    theta_solutions = np.zeros((8, n))
    
    # Step 1: θ3 using PK3 (distance constraint)
    noapHst0if = H_target @ np.linalg.inv(hst0) @ np.append(pf, 1)
    pkp = noapHst0if[:3]
    de = np.linalg.norm(pkp - pk)
    t3 = paden_kahan_three(twist[:, 2:3], pf, pk, de)
    
    theta_solutions[0:4, 2] = t3[0]
    theta_solutions[4:8, 2] = t3[1]
    
    # Step 2: θ1 and θ2 using PK2
    for i in [0, 4]:
        pfpt = expScrew(np.append(twist[:, 2], theta_solutions[i, 2])) @ np.append(pf, 1)
        pfp = pfpt[:3]
        t1t2 = paden_kahan_two(twist[:, 0], twist[:, 1], pfp, pkp)
        
        theta_solutions[i, 0:2] = t1t2[0]
        theta_solutions[i + 1, 0:2] = t1t2[0]
        theta_solutions[i + 2, 0:2] = t1t2[1]
        theta_solutions[i + 3, 0:2] = t1t2[1]
    
    # Step 3: θ4 and θ5 using PK2
    noapHst0ip = H_target @ np.linalg.inv(hst0) @ np.append(pf, 1)
    for i in range(0, 8, 2):
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 0], theta_solutions[i, 0]))) @ noapHst0ip
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 1], theta_solutions[i, 1]))) @ pk2pt
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 2], theta_solutions[i, 2]))) @ pk2pt
        pk2p = pk2pt[:3]
        
        t4t5 = paden_kahan_two(twist[:, 3], twist[:, 4], pf, pk2p)
        theta_solutions[i:i+2, 3:5] = t4t5
    
    # Step 4: θ6 using PK1
    noapHst0io = H_target @ np.linalg.inv(hst0) @ np.append(pk, 1)
    for i in range(8):
        pk2pt = noapHst0io.copy()
        for j in range(5):
            pk2pt = np.linalg.inv(expScrew(np.append(twist[:, j], theta_solutions[i, j]))) @ pk2pt
        pk3p = pk2pt[:3]
        theta_solutions[i, 5] = paden_kahan_one(twist[:, 5:6], po, pk3p)
    
    return theta_solutions


def ik_scara(H_target: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics for SCARA 4DOF robot (RRTΘ configuration).
    
    Uses Pardos-Gotor and Paden-Kahan subproblems:
    - PG1 for θ3 (prismatic translation)
    - PG4 for θ1, θ2 (two parallel rotations)
    - PK1 for θ4 (final rotation)
    
    Parameters
    ----------
    H_target : np.ndarray, shape (4, 4)
        Target end-effector pose
    
    Returns
    -------
    np.ndarray, shape (2, 4)
        Two possible joint configurations [θ1, θ2, d3, θ4]
    """
    config = get_robot_config('SCARA')
    twist = config.twist
    hst0 = config.hst0
    points = config.characteristic_points
    
    po = points['po']
    pf = points['pf']
    
    theta_solutions = np.zeros((2, 4))
    
    # Step 1: θ3 (prismatic) using PG1
    pkp = H_target @ np.linalg.inv(hst0) @ np.append(pf, 1)
    theta_solutions[0, 2] = pardos_gotor_one(twist[:, 2:3], pf, pkp[:3])
    theta_solutions[1, 2] = theta_solutions[0, 2]
    
    # Step 2: θ1 and θ2 using PG4 (parallel rotations)
    pfp = expScrew(np.hstack((twist[:, 2], theta_solutions[0, 2]))) @ np.append(pf, 1)
    th12 = pardos_gotor_four(twist[:, 0], twist[:, 1], pfp[:3], pkp[:3])
    theta_solutions[0:2, 0:2] = th12
    
    # Step 3: θ4 using PK1
    noapHst0io = H_target @ np.linalg.inv(hst0) @ np.append(po, 1)
    for i in range(2):
        pk3p = np.linalg.inv(expScrew(np.hstack((twist[:, 0], theta_solutions[i, 0])))) @ noapHst0io
        pk3p = np.linalg.inv(expScrew(np.hstack((twist[:, 1], theta_solutions[i, 1])))) @ pk3p
        pk3p = np.linalg.inv(expScrew(np.hstack((twist[:, 2], theta_solutions[i, 2])))) @ pk3p
        theta_solutions[i, 3] = paden_kahan_one(twist[:, 3:4], po, pk3p[:3])
    
    return theta_solutions


def ik_ur(H_target: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics for Universal Robots UR5 6DOF robot.

    Ported from the validated legacy Screws implementation. It uses:
    - PG5 for theta1
    - PG3 + PK1 for theta5
    - direct orientation relation for theta6
    - PG8 for theta2, theta3 and theta4
    """
    config = get_robot_config('UR')
    twist = config.twist
    hst0 = config.hst0
    points = config.characteristic_points

    pg = points['pg']
    pp = points['pp']
    theta_solutions = np.zeros((8, 6))

    # Step 1: theta1 using PG5
    noap_hst0_ig = H_target @ np.linalg.inv(hst0) @ np.append(pg, 1.0)
    pk1 = noap_hst0_ig[:3]
    t1 = pardos_gotor_five(twist[:, 0:1], pg, pk1)

    w1 = twist[3:, 0]
    v1 = twist[:3, 0]
    r1 = np.cross(w1, v1) / np.linalg.norm(w1) ** 2

    v = pk1 - r1
    vp1 = v - np.outer(w1, w1) @ v
    nvp = np.linalg.norm(vp1)

    u = pg - r1
    up1 = u - np.outer(w1, w1) @ u
    nup = np.linalg.norm(up1)

    if nvp < 1e-12 or nup < 1e-12:
        t11, t12 = t1[0], t1[1]
    else:
        ratio_v = np.clip(pg[1] / nvp, -1.0, 1.0)
        ratio_u = np.clip(pg[1] / nup, -1.0, 1.0)
        t11 = t1[0] - np.arcsin(ratio_v) + np.arcsin(ratio_u)
        t12 = t1[1] + np.arcsin(ratio_v) + np.arcsin(ratio_u)

    theta_solutions[0:4, 0] = np.real(t11)
    theta_solutions[4:8, 0] = np.real(t12)

    # Step 2: theta5 using PG3 and PK1
    noap_hst0_ip = H_target @ np.linalg.inv(hst0) @ np.append(pp, 1.0)
    x_translation = np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
    for i in range(0, 6, 4):
        pk2ph = np.linalg.inv(expScrew(np.append(twist[:, 0], theta_solutions[i, 0]))) @ noap_hst0_ip
        pk2p = pk2ph[:3]
        t7 = pardos_gotor_three(
            x_translation,
            np.append(pk2p[:2], 0.0),
            np.append(pg[:2], 0.0),
            np.linalg.norm(pp - pg)
        )
        pk2 = pk2p + np.array([1.0, 0.0, 0.0]) * t7[1]
        t51 = paden_kahan_one(twist[:, 4:5], pp, pk2)
        theta_solutions[i:i + 2, 4] = np.real(t51)
        theta_solutions[i + 2:i + 4, 4] = np.real(-t51)

    # Step 3: theta6 from orientation relation
    ox, oy = H_target[0, 1], H_target[1, 1]
    nx, ny = H_target[0, 0], H_target[1, 0]
    for i in range(0, 8, 2):
        s1 = np.sin(theta_solutions[i, 0])
        c1 = np.cos(theta_solutions[i, 0])
        s5 = np.sin(theta_solutions[i, 4])
        if abs(s5) < 1e-12:
            t61a = 0.0
        else:
            t61a = np.arctan2((ox * s1 - oy * c1) / s5, (ny * c1 - nx * s1) / s5)
        theta_solutions[i:i + 2, 5] = np.real(t61a)

    # Step 4: theta2-theta4 using PG8
    for i in range(0, 8, 2):
        Hp = expScrew(np.append(twist[:, 5], theta_solutions[i, 5])) @ hst0
        Hp = expScrew(np.append(twist[:, 4], theta_solutions[i, 4])) @ Hp
        Hk = np.linalg.inv(expScrew(np.append(twist[:, 0], theta_solutions[i, 0]))) @ H_target
        t234 = pardos_gotor_eight(twist[:, 1], twist[:, 2], twist[:, 3], Hp, Hk)
        theta_solutions[i:i + 2, 1:4] = t234

    return theta_solutions


def ik_endo(H_target: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics for Endoscopic 5DOF robot (3R2P configuration).
    
    Uses Pardos-Gotor and Paden-Kahan subproblems:
    - PG3 for total prismatic displacement (d4 + d5)
    - PK2 for θ1, θ2 (two rotations)
    - PK1 for θ3 (final rotation)
    - Divide prismatic displacement equally between d4 and d5 (colinear axes)
    
    Parameters
    ----------
    H_target : np.ndarray, shape (4, 4)
        Target end-effector pose
    
    Returns
    -------
    np.ndarray, shape (4, 5)
        Four possible joint configurations [θ1, θ2, θ3, d4, d5]
        where d4 and d5 are colinear prismatic joints sharing the displacement
    """
    config = get_robot_config('ENDO')
    twist = config.twist
    hst0 = config.hst0
    points = config.characteristic_points
    
    po = points['po']
    pf = points['pf']
    pp = points['pp']
    
    theta_solutions = np.zeros((4, 5))
    
    # Step 1: Total prismatic displacement (d4 + d5) using PG3
    pkf = H_target @ np.linalg.inv(hst0) @ np.append(pf, 1)
    # Use twist column 3 (4th joint) for calculation
    theta4_total = pardos_gotor_three(twist[:, 3:4], pf, po, np.linalg.norm(pkf[0:3] - po))
    
    # Divide total displacement equally between d4 and d5
    theta_solutions[0:2, 3] = theta4_total[0] / 2.0  # d4 = half
    theta_solutions[0:2, 4] = theta4_total[0] / 2.0  # d5 = half
    theta_solutions[2:4, 3] = theta4_total[1] / 2.0  # d4 = half
    theta_solutions[2:4, 4] = theta4_total[1] / 2.0  # d5 = half
    
    # Step 2: θ1 and θ2 using PK2
    pkf = H_target @ np.linalg.inv(hst0) @ np.append(pf, 1)
    for i in range(2):
        # Use total displacement for FK calculation
        TwMag_4 = np.hstack((twist[:, 3], theta4_total[i]))
        Hpf = expScrew(TwMag_4) @ np.append(pf, 1)
        pff = Hpf[:3]
        Th1Th2 = paden_kahan_two(twist[:, 0], twist[:, 1], pff, pkf[:3])
        theta_solutions[2*i, 0:2] = Th1Th2[0]
        theta_solutions[2*i+1, 0:2] = Th1Th2[1]
    
    # Step 3: θ3 using PK1
    noap_if = H_target @ np.linalg.inv(hst0) @ np.append(pp, 1)
    for i in range(4):
        # Use total displacement for FK calculation
        total_disp = theta_solutions[i, 3] + theta_solutions[i, 4]
        TwMag_4 = np.hstack((twist[:, 3], total_disp))
        Hpp = expScrew(TwMag_4) @ np.append(pp, 1)
        pfp = Hpp[:3]
        pkp = np.linalg.inv(expScrew(np.hstack((twist[:, 0], theta_solutions[i, 0])))) @ noap_if
        pkp = np.linalg.inv(expScrew(np.hstack((twist[:, 1], theta_solutions[i, 1])))) @ pkp
        theta_solutions[i, 2] = paden_kahan_one(twist[:, 2:3], pfp, pkp[:3])
    
    return theta_solutions


def ik_r700(H_target: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics for R700 5DOF robot (5R configuration).
    
    Uses Pardos-Gotor and Paden-Kahan subproblems:
    - PG7 for θ1, θ2, θ3 (three rotations: one skew + two parallel)
    - PK2 for θ4, θ5 (two rotations)
    
    Parameters
    ----------
    H_target : np.ndarray, shape (4, 4)
        Target end-effector pose
    
    Returns
    -------
    np.ndarray, shape (8, 5)
        Eight possible joint configurations [θ1, θ2, θ3, θ4, θ5]
    
    Notes
    -----
    This robot uses PG7 which combines a skew axis with two parallel axes,
    producing up to 8 solutions.
    """
    config = get_robot_config('R700')
    twist = config.twist
    hst0 = config.hst0
    points = config.characteristic_points
    
    pp = points['pp']
    
    theta_solutions = np.zeros((8, 5))
    
    # Step 1: θ1, θ2, θ3 using PG7
    pkp = H_target @ np.linalg.inv(hst0) @ np.append(pp, 1)
    Theta123 = pardos_gotor_seven(twist[:, 0], twist[:, 1], twist[:, 2], pp, pkp[0:3])
    
    if Theta123 is not None:
        theta_solutions[:4, :3] = Theta123
    
    # Step 2: θ4 and θ5 using PK2
    noapHst0ip = H_target @ np.linalg.inv(hst0) @ np.append(pp, 1)
    for i in range(0, 8, 2):
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 0], theta_solutions[i, 0]))) @ noapHst0ip
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 1], theta_solutions[i, 1]))) @ pk2pt
        pk2pt = np.linalg.inv(expScrew(np.append(twist[:, 2], theta_solutions[i, 2]))) @ pk2pt
        pk2p = pk2pt[:3]
        
        t4t5 = paden_kahan_two(twist[:, 3], twist[:, 4], pp, pk2p)
        theta_solutions[i:i+2, 3:5] = t4t5
    
    return theta_solutions


def solve_ik(robot_name: str, H_target: np.ndarray) -> np.ndarray:
    """
    Unified interface for inverse kinematics of all robots.
    
    Parameters
    ----------
    robot_name : str
        Name of the robot ('PUMA', 'UR', 'SCARA', 'ENDO', 'R700')
    H_target : np.ndarray, shape (4, 4)
        Target end-effector pose
    
    Returns
    -------
    np.ndarray
        Array of joint configurations. Shape depends on robot:
        - PUMA: (8, 6)
        - UR: (8, 6)  
        - SCARA: (2, 4)
        - ENDO: (4, 4)
        - R700: (8, 5)
    
    Raises
    ------
    ValueError
        If robot_name is not supported
    
    Examples
    --------
    >>> H_target = np.eye(4)
    >>> H_target[:3, 3] = [0.5, 0.2, 0.4]
    >>> solutions = solve_ik('PUMA', H_target)
    >>> print(f"Found {len(solutions)} solutions")
    """
    robot_key = robot_name.upper()
    ik_solvers = {
        'PUMA': ik_puma,
        'UR': ik_ur,
        'UR5': ik_ur,
        'SCARA': ik_scara,
        'ENDO': ik_endo,
        'R700': ik_r700
    }
    
    if robot_key not in ik_solvers:
        available = ', '.join(ik_solvers.keys())
        raise ValueError(f"Robot '{robot_name}' not supported. Available: {available}")
    
    return ik_solvers[robot_key](H_target)


def filter_valid_solutions(solutions: np.ndarray, H_target: np.ndarray, 
                           robot_name: str, max_error: float = 1e-3,
                           max_orientation_error: float = np.inf,
                           return_details: bool = False):
    """
    Filter IK solutions by verifying them with forward kinematics.
    
    Parameters
    ----------
    solutions : np.ndarray
        Array of joint configurations from IK solver
    H_target : np.ndarray, shape (4, 4)
        Target pose used for verification
    robot_name : str
        Name of the robot
    max_error : float, optional
        Maximum allowed position error in meters (default: 1e-3)
    
    Returns
    -------
    valid_solutions : np.ndarray
        Filtered array containing only valid solutions
    errors : np.ndarray
        Position errors for each solution
    
    Examples
    --------
    >>> solutions = solve_ik('PUMA', H_target)
    >>> valid, errors = filter_valid_solutions(solutions, H_target, 'PUMA')
    >>> print(f"Valid solutions: {len(valid)}/{len(solutions)}")
    """
    config = get_robot_config(robot_name)
    twist = config.twist
    hst0 = config.hst0
    pd = H_target[:3, 3]
    
    position_errors = np.zeros(len(solutions))
    orientation_errors = np.zeros(len(solutions))
    valid_mask = np.ones(len(solutions), dtype=bool)
    status = np.full(len(solutions), 'valid', dtype=object)
    
    for i, q in enumerate(solutions):
        try:
            # Forward kinematics verification
            TwMag = np.vstack([twist, q])
            H_result = forward_kinematics_poe(TwMag) @ hst0
            p_result = H_result[:3, 3]
            
            position_error = np.linalg.norm(p_result - pd)
            orientation_error = np.linalg.norm(H_result[:3, :3] - H_target[:3, :3], ord='fro')
            position_errors[i] = position_error
            orientation_errors[i] = orientation_error
            
            # Mark as invalid if error exceeds threshold
            if not np.isfinite(position_error) or not np.isfinite(orientation_error):
                valid_mask[i] = False
                status[i] = 'invalid_nonfinite'
            elif position_error > max_error or orientation_error > max_orientation_error:
                valid_mask[i] = False
                status[i] = 'invalid_error'
                
        except Exception:
            position_errors[i] = np.inf
            orientation_errors[i] = np.inf
            valid_mask[i] = False
            status[i] = 'fk_error'
    
    if return_details:
        return {
            'valid_solutions': solutions[valid_mask],
            'position_errors': position_errors,
            'orientation_errors': orientation_errors,
            'status': status,
            'valid_mask': valid_mask,
            'num_valid': int(np.sum(valid_mask)),
        }

    return solutions[valid_mask], position_errors[valid_mask]


__all__ = [
    'ik_puma',
    'ik_ur',
    'ik_scara',
    'ik_endo',
    'ik_r700',
    'solve_ik',
    'filter_valid_solutions'
]
