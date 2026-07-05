# ------------------------------------------------------------------------------
# Generate Complexity Maps for CCCNet-s (improved ICTNet) on CamVid test set
#
# Outputs TWO types of complexity maps:
#   1. ONLINE complexity labels (from GT annotations) — SHARP, like paper figure
#      *_complexity_gt_*.png — the "ground truth" complexity that replaces ICNet
#   2. MODEL-PREDICTED IC maps (from ICSP heads) — what the model actually learns
#      *_ic_layer*_*.png — inherently blurrier due to low-resolution IC heads
# ------------------------------------------------------------------------------

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _init_paths
import models
from configs import config, update_config
from utils.online_complexity import OnlineComplexityLabel


def parse_args():
    parser = argparse.ArgumentParser(description='Generate Complexity Maps')
    parser.add_argument('--cfg',
                        default='configs/camvid/ictednet_small_camvid_train_full_1000ep.yaml',
                        type=str)
    parser.add_argument('--model_file',
                        default='new_output/camvid/ictednet_small_camvid_train_full_1000ep_2026-07-04-21-06/best.pt',
                        type=str)
    parser.add_argument('--output_dir',
                        default='new_output/camvid/complexity_maps',
                        type=str)
    parser.add_argument('--gpu', default=0, type=int)
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isabs(args.cfg):
        args.cfg = os.path.join(project_root, args.cfg)
    if not os.path.isabs(args.model_file):
        args.model_file = os.path.join(project_root, args.model_file)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(project_root, args.output_dir)

    return args


def load_model(cfg, model_file, gpu):
    """Load model with augment=True to get all 3 IC map layers."""
    device = torch.device(f'cuda:{gpu}')

    model_name = getattr(models, cfg.MODEL.SUBNAME)
    model = model_name.get_seg_model(cfg, imgnet_pretrained=False)

    checkpoint = torch.load(model_file, map_location='cpu')
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    model_dict = model.state_dict()
    cleaned_dict = {}
    for k, v in state_dict.items():
        # Strip "model." (FullModel) or "module." (DataParallel) prefix
        if k.startswith('model.'):
            key = k[6:]
        elif k.startswith('module.'):
            key = k[7:]
        else:
            key = k
        if key in model_dict and model_dict[key].shape == v.shape:
            cleaned_dict[key] = v

    model_dict.update(cleaned_dict)
    model.load_state_dict(model_dict, strict=False)
    print(f'Loaded {len(cleaned_dict)} parameters from {model_file}')

    model = model.to(device).eval()
    return model, device


# CamVid label mapping: training ID -> class index
# LabeledApproved_full uses these RGB values
camvid_label_map = {
    (128, 128, 128): 0,   # Sky
    (128, 0, 0):     1,   # Building
    (192, 192, 128): 2,   # Pole
    (128, 64, 128):  3,   # Road
    (0, 0, 192):     4,   # Sidewalk
    (64, 64, 128):   5,   # Tree
    (128, 128, 0):   6,   # SignSymbol
    (192, 128, 128): 7,   # Fence
    (64, 0, 128):    8,   # Car
    (64, 64, 0):     9,   # Pedestrian
    (0, 128, 192):   10,  # Bicyclist
}


def label_rgb_to_class_id(label_img):
    """Convert CamVid RGB label image to class index tensor."""
    h, w = label_img.shape[:2]
    class_ids = 255 * np.ones((h, w), dtype=np.int64)
    for rgb, cls_id in camvid_label_map.items():
        mask = (label_img[:, :, 0] == rgb[0]) & \
               (label_img[:, :, 1] == rgb[1]) & \
               (label_img[:, :, 2] == rgb[2])
        class_ids[mask] = cls_id
    return class_ids


def save_complexity_map(c_np, base_name, suffix, output_dir):
    """Save a complexity map as both gray and color JET images."""
    # c_np: (H, W) numpy array, values in [0, 1]

    # Gray
    gray = (c_np * 255).clip(0, 255).astype(np.uint8)
    gray_path = os.path.join(output_dir, f'{base_name}_{suffix}_gray.png')
    cv2.imwrite(gray_path, gray)

    # Color JET
    color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    color_path = os.path.join(output_dir, f'{base_name}_{suffix}_color.png')
    cv2.imwrite(color_path, color)

    # Overlay on image (for paper-quality visualization)
    return gray


def overlay_complexity_on_image(img_bgr, c_np, base_name, suffix, output_dir, alpha=0.5):
    """Overlay complexity heatmap on the original image (like paper figure)."""
    gray = (c_np * 255).clip(0, 255).astype(np.uint8)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    # Resize color to match img if needed
    if color.shape[:2] != img_bgr.shape[:2]:
        color = cv2.resize(color, (img_bgr.shape[1], img_bgr.shape[0]))

    overlay = cv2.addWeighted(img_bgr, 1 - alpha, color, alpha, 0)
    overlay_path = os.path.join(output_dir, f'{base_name}_{suffix}_overlay.png')
    cv2.imwrite(overlay_path, overlay)


def main():
    args = parse_args()
    args.opts = []
    update_config(config, args)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f'Output directory: {args.output_dir}')

    # Load model
    model, device = load_model(config, args.model_file, args.gpu)

    # Initialize online complexity generator (same config as training)
    online_complexity = OnlineComplexityLabel(
        num_classes=config.DATASET.NUM_CLASSES,
        window_size=config.ONLINE_COMPLEXITY.WINDOW_SIZE,
        boundary_width=config.ONLINE_COMPLEXITY.BOUNDARY_WIDTH,
        alpha=config.ONLINE_COMPLEXITY.ALPHA,
        beta=config.ONLINE_COMPLEXITY.BETA,
        gamma=config.ONLINE_COMPLEXITY.GAMMA,
        ignore_label=config.TRAIN.IGNORE_LABEL,
    )

    # Read test image list
    test_list_path = None
    for candidate in [
        os.path.join('/root/autodl-tmp/datasets', config.DATASET.TEST_SET),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'datasets', config.DATASET.TEST_SET),
    ]:
        if os.path.exists(candidate):
            test_list_path = candidate
            break

    if test_list_path is None:
        raise FileNotFoundError(f'Cannot find test list: {config.DATASET.TEST_SET}')

    print(f'Test list: {test_list_path}')
    with open(test_list_path, 'r') as f:
        test_lines = [line.strip() for line in f if line.strip()]

    print(f'Total test images: {len(test_lines)}')

    # Image preprocessing params
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # Sub-directories for organization
    dir_gt = os.path.join(args.output_dir, '01_gt_complexity')
    dir_pred = os.path.join(args.output_dir, '02_pred_complexity')
    dir_overlay = os.path.join(args.output_dir, '03_overlay')
    os.makedirs(dir_gt, exist_ok=True)
    os.makedirs(dir_pred, exist_ok=True)
    os.makedirs(dir_overlay, exist_ok=True)

    with torch.no_grad():
        for line in tqdm(test_lines, desc='Generating complexity maps'):
            parts = line.split()
            img_path = parts[0]
            label_path = parts[1] if len(parts) > 1 else None

            # Resolve image path
            if not os.path.exists(img_path):
                basename = os.path.basename(img_path)
                img_path = os.path.join('/root/autodl-tmp/datasets/CamVid/701_StillsRaw_full', basename)

            # Read image
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is None:
                print(f'  [WARN] Cannot read {img_path}, skipping')
                continue

            orig_h, orig_w = img.shape[:2]
            base_name = os.path.splitext(os.path.basename(img_path))[0]

            # ============================================================
            # Type 1: ONLINE COMPLEXITY GT LABELS (SHARP — paper equivalent)
            # C = alpha*C_boundary + beta*C_entropy + gamma*C_rare
            # Computed at FULL resolution from GT annotations
            # ============================================================
            if label_path and os.path.exists(label_path):
                label_img = cv2.imread(label_path, cv2.IMREAD_COLOR)
                if label_img is not None:
                    # RGB -> class IDs
                    class_ids = label_rgb_to_class_id(label_img)
                    labels_tensor = torch.from_numpy(class_ids).unsqueeze(0).to(device)

                    # Generate complexity label at full resolution
                    c_gt = online_complexity(labels_tensor)  # (1, 1, H, W)
                    c_gt_np = c_gt.squeeze().cpu().numpy()

                    # Save GT complexity (sharp, full-resolution)
                    save_complexity_map(c_gt_np, base_name, 'complexity_gt', dir_gt)
                    overlay_complexity_on_image(img, c_gt_np, base_name, 'complexity_gt', dir_overlay)

                    # Also save individual components for analysis
                    C_b = online_complexity.compute_boundary_complexity(
                        labels_tensor, (labels_tensor != 255))
                    C_e = online_complexity.compute_entropy_complexity(
                        labels_tensor, (labels_tensor != 255))
                    C_r = online_complexity.compute_rare_class_complexity(
                        labels_tensor, (labels_tensor != 255))

                    save_complexity_map(C_b.squeeze().cpu().numpy(), base_name, 'component_boundary', dir_gt)
                    save_complexity_map(C_e.squeeze().cpu().numpy(), base_name, 'component_entropy', dir_gt)
                    save_complexity_map(C_r.squeeze().cpu().numpy(), base_name, 'component_rare', dir_gt)
            else:
                print(f'  [WARN] No label found for {base_name}, skipping GT complexity')

            # ============================================================
            # Type 2: MODEL-PREDICTED IC MAPS (from ICSP heads at 1/4 res)
            # These WILL be blurrier than GT — inherent to architecture
            # ============================================================
            # Preprocess image
            test_h, test_w = config.TEST.IMAGE_SIZE[1], config.TEST.IMAGE_SIZE[0]
            img_resized = cv2.resize(img, (test_w, test_h))
            img_float = img_resized.astype(np.float32)[:, :, ::-1] / 255.0
            img_float = (img_float - mean) / std
            img_tensor = torch.from_numpy(img_float.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)

            # Forward — augment=True returns [seg_outputs], [ic_map_1, ic_map_2, ic_map_3]
            # IC maps are already sigmoid, at 720×960
            _, ic_maps = model(img_tensor)

            layer_names = ['ic_layer1', 'ic_layer2', 'ic_layer3']

            for idx, (ic_map, lname) in enumerate(zip(ic_maps, layer_names)):
                ic_np = ic_map.squeeze().cpu().numpy()  # (720, 960) — already at test resolution

                # Resize to original image size (single interpolation)
                ic_np_orig = cv2.resize(ic_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

                save_complexity_map(ic_np_orig, base_name, lname, dir_pred)
                overlay_complexity_on_image(img, ic_np_orig, base_name, lname, dir_overlay)

            # Fused (average of 3 layers)
            fused = torch.stack(ic_maps, dim=0).mean(dim=0)
            fused_np = fused.squeeze().cpu().numpy()
            fused_np = cv2.resize(fused_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            save_complexity_map(fused_np, base_name, 'ic_fused', dir_pred)
            overlay_complexity_on_image(img, fused_np, base_name, 'ic_fused', dir_overlay)

            # ============================================================
            # Also save the original input image for reference
            # ============================================================
            cv2.imwrite(os.path.join(args.output_dir, f'{base_name}_input.png'), img)

    # Summary
    n_pred = len([f for f in os.listdir(dir_pred) if f.endswith('.png')])
    n_gt = len([f for f in os.listdir(dir_gt) if f.endswith('.png')])
    n_overlay = len([f for f in os.listdir(dir_overlay) if f.endswith('.png')])

    print(f'\nDone!')
    print(f'  01_gt_complexity/ : {n_gt} files — SHARP complexity from GT (paper equivalent)')
    print(f'  02_pred_complexity/: {n_pred} files — model IC head predictions (blurrier)')
    print(f'  03_overlay/       : {n_overlay} files — heatmap overlaid on input image')
    print(f'  *.png input images for reference')
