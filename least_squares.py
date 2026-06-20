import numpy as np
from tqdm import tqdm
import cv2

def solve_least_squares(I, L, rows, cols, mask):
    """
    Least squares solution for normal estimation and albedo recovery.
    
    Parameters:
        imgn (list of str): List of image file paths.
        L (numpy.ndarray): Light directions (11, 3).
        rows (numpy.ndarray): Row indices of the object pixels.
        cols (numpy.ndarray): Column indices of the object pixels.

    Returns:
        normal (numpy.ndarray): Estimated surface normals.
        albedo (numpy.ndarray): Estimated albedo.
    """
    h, w = mask.shape
    normal = np.zeros((h, w, 3))
    albedo = np.zeros((h, w))
    # TODO: Fill this functions

    L_pinv = np.linalg.pinv(L)

    for i in tqdm(range(len(rows)), desc='Solving least squares'):
        # TODO: Fill this functions
        # Important Notes: opencv uses BGR, not RGB

        r = rows[i]
        c = cols[i]

        # Collect intensity values across all N images for pixel (r, c)
        # shape is (N,)
        i_vec = I[i, :]

        # Solve G = alpha * normal via least squares
        G = L_pinv.dot(i_vec)  # shape (3,)

        # Compute albedo as the norm of G
        alb = np.linalg.norm(G)
        
        if alb > 1e-6:  # to avoid divide-by-zero
            # Normal is G normalized
            n = G / alb
        else:
            alb = 0
            n = np.zeros(3)

        # Store in output arrays
        albedo[r, c] = alb
        normal[r, c, 0] = n[0]
        normal[r, c, 1] = n[1]
        normal[r, c, 2] = n[2]
        
    
    return normal, albedo