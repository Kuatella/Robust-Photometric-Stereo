import numpy as np
import cv2

def relight_object(normal_map, albedo_map, light_dir, mask):
    """
    Generate relit image using estimated normal map and albedo.
    
    Parameters:
        normal_map (numpy.ndarray): Estimated surface normal map (HxWx3)
        albedo_map (numpy.ndarray): Estimated albedo map (HxW)
        light_dir (numpy.ndarray): New light direction (3,)
        mask (numpy.ndarray): Binary mask of valid pixels (HxW)
    
    Returns:
        relit_img (numpy.ndarray): Image relit under the new light direction (HxW)
    """
    # TODO: Fill this functions
    # Important Notes: Consider Channels 


    # Dot product: normal_map dot light_dir => shape (H,W)
    # Then multiply by albedo. 
    # We also clamp negative values if we want purely diffuse shading (Lambertian).
    dot_nl = (normal_map * light_dir).sum(axis=2)  # shape (H, W)
    relit_img = dot_nl * albedo_map

    # Optional: clamp any negative shading to 0
    relit_img = np.clip(relit_img, 0, 1)

    # Apply mask
    relit_img *= mask

    return relit_img