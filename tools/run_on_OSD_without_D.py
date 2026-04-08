# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import argparse
import glob
import os
import cv2
import imageio
import numpy as np
import sys
from pathlib import Path

# Setup paths
_UOAIS_ROOT = str(Path(__file__).resolve().parent.parent)
if _UOAIS_ROOT not in sys.path:
    sys.path.insert(0, _UOAIS_ROOT)

from detectron2.engine import DefaultPredictor
from adet.config import get_cfg
from adet.utils.post_process import detector_postprocess
from utils import *
from foreground_segmentation.model import Context_Guided_Network
from tools.uoais_post_processing import process_and_save_uoais_results

def get_parser():
    parser = argparse.ArgumentParser(description="UOAIS OSD Inference")
    parser.add_argument("--config-file", default="configs/R50_rgbdconcat_mlc_occatmask_hom_concat.yaml")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--use-cgnet", action="store_true")
    parser.add_argument("--cgnet-weight-path", type=str, default="./foreground_segmentation/rgbd_fg.pth")
    parser.add_argument("--dataset-path", type=str, default="./sample_data")
    return parser

if __name__ == "__main__":
    args = get_parser().parse_args()
    
    # Initialize UOAIS
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    predictor = DefaultPredictor(cfg)
    W, H = cfg.INPUT.IMG_SIZE

    # Initialize CG-Net
    fg_model = None
    if args.use_cgnet:
        print("Using CG-Net foreground filtering...")
        checkpoint = torch.load(args.cgnet_weight_path)
        fg_model = Context_Guided_Network(classes=2, in_channel=4)
        fg_model.load_state_dict(checkpoint['model'])
        fg_model.cuda().eval()

    # Load images
    rgb_paths = sorted(glob.glob(os.path.join(args.dataset_path, "**", "*.png"), recursive=True))
    if not rgb_paths:
        print(f"No images found in {args.dataset_path}")
        sys.exit(1)

    for rgb_path in rgb_paths:
        rgb_img = cv2.imread(rgb_path)
        rgb_img = cv2.resize(rgb_img, (W, H))
        depth_img = np.zeros((H, W, 3), dtype=np.uint8) # Fake depth

        # Model Inference
        uoais_input = np.concatenate([rgb_img, depth_img], -1) if cfg.INPUT.DEPTH else rgb_img
        outputs = predictor(uoais_input)
        instances = detector_postprocess(outputs['instances'], H, W).to('cpu')
       
        # Foreground Segmentation (CG-Net)
        fg_output = None
        if args.use_cgnet:
            fg_rgb = standardize_image(cv2.resize(rgb_img, (320, 240)))
            fg_depth = cv2.resize(depth_img, (320, 240))
            fg_input = torch.cat([array_to_tensor(fg_rgb).unsqueeze(0), 
                                 array_to_tensor(fg_depth[:,:,0:1]).unsqueeze(0)/255], 1)
            fg_output = fg_model(fg_input.cuda())
            fg_output = np.argmax(fg_output.cpu().data[0].numpy().transpose(1, 2, 0), axis=2)
            fg_output = cv2.resize(fg_output.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

        # Post-process and Save (Using external function)
        process_and_save_uoais_results(
            rgb_img=rgb_img,
            instances=instances,
            rgb_path=rgb_path,
            output_dir="output/osd_results_cleaned",
            fg_output=fg_output,
            min_area=150,
            keep_largest=False
        )
        print(f"Processed: {os.path.basename(rgb_path)}")