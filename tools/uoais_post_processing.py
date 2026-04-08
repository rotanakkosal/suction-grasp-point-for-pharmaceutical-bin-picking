import os
import json
import numpy as np
import cv2
from adet.utils.visualizer import visualize_pred_amoda_occ

# Clean Visible masks from the UOAIS result
def clean_visible_mask(
    visible_mask, 
    roi_mask, 
    min_area=150, 
    hole_area=80,
    keep_largest=True):

    mask = (visible_mask > 0).astype(np.uint8)
    mask = mask * (roi_mask > 0).astype(np.uint8)

    # Remove tiny connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean[labels == i] = 1
    mask = clean

    # Keep only the main object region
    if keep_largest:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            largest_id = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == largest_id).astype(np.uint8)

    # Fill small holes
    inv = 1 - mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    h, w = mask.shape
    filled = mask.copy()

    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        ww = stats[i, cv2.CC_STAT_WIDTH]
        hh = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        touches_border = (x == 0 or y == 0 or x + ww == w or y + hh == h)
        if not touches_border and area <= hole_area:
            filled[labels == i] = 1

    mask = filled

    # Optional light smoothing
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # final check
    if mask.sum() < min_area:
        return None

    return mask.astype(np.uint8)

def clean_uoais_instances(preds, pred_visibles, bboxes, pred_occs, scores=None, min_area=150, hole_area=80, keep_largest=False):
    """
    Clean a batch of UOAIS instances using clean_visible_mask.
    Returns cleaned and filtered numpy arrays.
    """
    cleaned_visibles = []
    keep_indices = []

    for i in range(len(pred_visibles)):
        cleaned = clean_visible_mask(
            pred_visibles[i], 
            preds[i], 
            min_area=min_area, 
            hole_area=hole_area, 
            keep_largest=keep_largest
        )
        if cleaned is not None:
            cleaned_visibles.append(cleaned)
            keep_indices.append(i)

    if not keep_indices:
        if scores is not None:
            return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Return only the instances that passed the cleaning filter
    if scores is not None:
        return preds[keep_indices], np.array(cleaned_visibles), bboxes[keep_indices], pred_occs[keep_indices], scores[keep_indices]
    return preds[keep_indices], np.array(cleaned_visibles), bboxes[keep_indices], pred_occs[keep_indices]

def process_and_save_uoais_results(
    rgb_img, 
    instances, 
    rgb_path, 
    output_dir, 
    fg_output=None, 
    min_area=150, 
    keep_largest=False):
    """
    Handles all post-prediction logic:
    1. CG-Net background filtering
    2. Instance cleaning
    3. 3-column Visualization
    4. Saving JSON and individual mask PNGs
    """
    H, W = rgb_img.shape[:2]
    image_name = os.path.basename(rgb_path)
    os.makedirs(output_dir, exist_ok=True)

    # Extract raw data from instances
    preds = instances.pred_masks.detach().cpu().numpy() 
    pred_visibles = instances.pred_visible_masks.detach().cpu().numpy() 
    bboxes = instances.pred_boxes.tensor.detach().cpu().numpy() 
    pred_occs = instances.pred_occlusions.detach().cpu().numpy() 
    scores = instances.scores.detach().cpu().numpy()

    # 1. Filter out background instances using CG-Net (if provided)
    if fg_output is not None:
        remove_idxs = []
        for i, pred_visible in enumerate(pred_visibles):
            iou = np.sum(np.bitwise_and(pred_visible, fg_output)) / np.sum(pred_visible)
            if iou < 0.5: remove_idxs.append(i)
        preds = np.delete(preds, remove_idxs, 0)
        pred_visibles = np.delete(pred_visibles, remove_idxs, 0)
        bboxes = np.delete(bboxes, remove_idxs, 0)
        pred_occs = np.delete(pred_occs, remove_idxs, 0)
        scores = np.delete(scores, remove_idxs, 0)

    # Store copy for visualization before cleaning
    pred_visibles_before = pred_visibles.copy()

    # 2. Apply custom cleaning
    preds_c, visibles_c, bboxes_c, occs_c, scores_c = clean_uoais_instances(
        preds, pred_visibles, bboxes, pred_occs, scores=scores, 
        min_area=min_area, keep_largest=keep_largest
    )

    # 3. Visualization Helper
    def get_vis(img, m, b, o):
        if len(o) == 0: return img
        idx = np.concatenate((np.where(o==1)[0], np.where(o==0)[0]))
        return visualize_pred_amoda_occ(img.copy(), m[idx], b[idx], o[idx])

    vis_orig = get_vis(rgb_img, pred_visibles_before, bboxes, pred_occs)
    vis_clean = get_vis(rgb_img, visibles_c, bboxes_c, occs_c)
    vis_all_img = np.hstack([rgb_img, vis_orig, vis_clean])

    # 4. Save visualization
    cv2.imwrite(os.path.join(output_dir, image_name), vis_all_img)

    # 5. Save individual masks and build JSON
    json_data = {
        "image_name": image_name,
        "image_height": H,
        "image_width": W,
        "instances": []
    }

    for i in range(len(visibles_c)):
        mask_filename = f"{image_name.split('.')[0]}_inst_{i:02d}_visible.png"
        cv2.imwrite(os.path.join(output_dir, mask_filename), (visibles_c[i] * 255).astype(np.uint8))
        
        box = bboxes_c[i]
        json_data["instances"].append({
            "instance_id": i,
            "score": round(float(scores_c[i]), 4),
            "bbox_xyxy": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
            "visible_mask_file": mask_filename
        })

    json_path = os.path.join(output_dir, f"{image_name.split('.')[0]}.json")
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    return vis_all_img
