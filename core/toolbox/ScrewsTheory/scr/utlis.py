import numpy as np

def axis2skew(w):
    """
    Generate a skew symmetric matrix from a vector (axis).
    
    r = axis2skew(w)
    
    Parameters:
        w : array-like (3,)
            A 3D vector [a1, a2, a3]
    
    Returns:
        r : ndarray (3,3)
            Skew-symmetric matrix
    """
    w = np.asarray(w)
    r = np.array([
        [0, -w[2], w[1]],
        [w[2], 0, -w[0]],
        [-w[1], w[0], 0]
    ])
    return r

def expAxAng(AxAng):
    """
        EXPAXANG Matrix Exponential of a Rigid Body ORIENTATION
        defined by the "Axis-Angle" (AxAng) [x y z theta] == [W theta] (1x4)
        into a matrix "RotM = exp(W^theta)" (3x3)
        Use in SO(3).
        %
        rotm = expAxAng(AxAng)
        %
        Returns a rotation matrix from the rotation of magnitude "theta"
        around the "vector" W = [x y Z], using Rodrigues's formula: 
        rotm(W,Th)=exp(W^ * Th)=I + W^ * sin(Th)+ W^ * W^ * (1-cos(Th)) 
        Con W^=axis2skew(W)
    """
    w = AxAng[:3]
    t = AxAng[3]
    ws = axis2skew(w)
    rotm = np.eye(3) + ws * np.sin(t) + np.matmul(ws, ws) * (1 - np.cos(t))
    return rotm

def expScrew(TwMag):
    """
    Matrix Exponential of a Rigid Body Motion by SCREW movement in SE(3).
    
    Parameters:
        TwMag : array-like (7,)
            The "Twist-Magnitude" vector [v(3); w(3); theta(1)]
    
    Returns:
        H : ndarray (4,4)
            Homogeneous transformation matrix (SE(3))
    """
    v = np.asarray(TwMag[0:3])
    w = np.asarray(TwMag[3:6])
    t = TwMag[6]
    
    if np.linalg.norm(w) == 0:  # Only translation
        r = np.eye(3)
        p = v * t
    else:
        r = expAxAng(np.hstack((w, t)))
        p = (np.eye(3) - r) @ np.cross(w, v)
        # For general screw (rotation + translation), uncomment the line below:
        # p += np.outer(w, w) @ v * t
    
    H = np.block([
        [r, p.reshape(3,1)],
        [np.zeros((1,3)), np.array([[1]])]
    ])
    
    return H

def joint2twist(Axis, Point, JointType):
    """
    Get the TWIST vector from the Joint AXIS and a POINT on that axis.
    
    Parameters:
        Axis : array-like (3,)
            The axis of the joint (unit vector)
        Point : array-like (3,)
            A point on the joint axis (in reference frame)
        JointType : str
            'rot' for rotation joint, 'tra' for translation joint
    
    Returns:
        xi : ndarray (6,)
            The twist vector [v; w]
    """
    Axis = np.asarray(Axis)
    Point = np.asarray(Point)
    
    if JointType == "rot":
        v = -np.cross(Axis, Point)
        w = Axis
        xi = np.hstack((v, w))
    elif JointType == "tra":
        v = Axis
        w = np.zeros(3)
        xi = np.hstack((v, w))
    else:
        xi = np.zeros(6)
        
    return xi

