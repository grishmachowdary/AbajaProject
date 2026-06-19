# =========================================================
# YOLOP + STEERING ANGLE DETECTION
# Based on working demo2.py pipeline — correct mask extraction
# =========================================================

import argparse
import os, sys
import shutil
import time
from pathlib import Path
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random
import numpy as np
import torchvision.transforms as transforms

from lib.config import cfg
from lib.utils.utils import create_logger, select_device, time_synchronized
from lib.models import get_net
from lib.dataset import LoadImages, LoadStreams
from lib.core.general import non_max_suppression, scale_coords
from lib.utils import plot_one_box, show_seg_result
from lib.core.function import AverageMeter
from tqdm import tqdm


# =========================================================
# NORMALIZATION
# =========================================================

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])


# =========================================================
# STEERING SMOOTHING
# =========================================================

angle_history = deque(maxlen=7)

def smooth_angle(angle):
    angle_history.append(angle)
    return sum(angle_history) / len(angle_history)


# =========================================================
# CURVED PATH VISUALIZATION
# =========================================================

def draw_curved_path(frame, angle):
    h, w = frame.shape[:2]
    center_x  = w // 2
    curvature = angle / 45.0
    points = []
    for i in range(1, 25):
        y = h - i * 20
        x = int(center_x + curvature * (i ** 2) * 1.2)
        points.append((x, y))
    for i in range(len(points) - 1):
        cv2.line(frame, points[i], points[i + 1], (0, 255, 255), 3)
    return frame


# =========================================================
# STEERING HUD
# =========================================================

def draw_steering_hud(frame, angle, direction, offset, dir_color):
    h, w = frame.shape[:2]

    # Semi-transparent dark box behind text
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (340, 180), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    cv2.putText(frame, f"Angle : {angle:+.1f} deg",
                (35, 60),  cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
    cv2.putText(frame, f"Offset: {offset:+.1f} px",
                (35, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 0), 2)
    cv2.putText(frame, direction,
                (35, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, dir_color, 3)

    # Vehicle centre line — magenta
    cv2.line(frame, (w // 2, h), (w // 2, h - 130), (255, 0, 255), 2)


# =========================================================
# STEERING CALCULATION FROM LANE MASK
# =========================================================

def compute_steering(ll_seg_mask):
    """
    Returns (steering_angle, direction, offset, lane_center_x) or None if not enough points.
    """
    h, w = ll_seg_mask.shape

    roi_start   = int(h * 0.60)
    lane_roi    = ll_seg_mask[roi_start:, :]
    lane_points = np.where(lane_roi > 0)

    if len(lane_points[1]) < 300:
        return None

    x_coords = lane_points[1]
    y_coords = lane_points[0]
    mid_x    = w // 2

    left_mask  = x_coords < mid_x
    right_mask = x_coords >= mid_x

    left_xs  = x_coords[left_mask];  left_ys  = y_coords[left_mask]
    right_xs = x_coords[right_mask]; right_ys = y_coords[right_mask]

    if len(left_xs) < 50 or len(right_xs) < 50:
        return None

    left_fit  = np.polyfit(left_ys,  left_xs,  2)
    right_fit = np.polyfit(right_ys, right_xs, 2)
    y_eval    = lane_roi.shape[0] - 1

    left_x  = np.polyval(left_fit,  y_eval)
    right_x = np.polyval(right_fit, y_eval)

    lane_center  = (left_x + right_x) / 2
    frame_center = w / 2
    offset       = lane_center - frame_center

    angle = np.degrees(np.arctan(offset / 250))
    angle = smooth_angle(angle)

    if angle > 5:
        direction = "RIGHT";    dir_color = (0, 80, 255)
    elif angle < -5:
        direction = "LEFT";     dir_color = (255, 80, 0)
    else:
        direction = "STRAIGHT"; dir_color = (0, 255, 0)

    return angle, direction, offset, int(lane_center), dir_color


# =========================================================
# MAIN DETECT
# =========================================================

def detect(cfg, opt):

    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'demo')
    device        = select_device(logger, opt.device)

    # ── output folder ──────────────────────────────────────
    if os.path.exists(opt.save_dir):
        try:
            shutil.rmtree(opt.save_dir)
        except PermissionError:
            opt.save_dir = opt.save_dir + "_" + str(int(time.time()))
    os.makedirs(opt.save_dir, exist_ok=True)

    # CPU → no half precision
    half = False

    # ── model ─────────────────────────────────────────────
    model = get_net(cfg)
    weights_path = opt.weights[0] if isinstance(opt.weights, list) else opt.weights
    checkpoint   = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()

    # ── dataset ───────────────────────────────────────────
    is_webcam = opt.source.isnumeric()
    if is_webcam:
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)

    names  = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(names))]

    # Warm-up (GPU only — skip on CPU)
    t0 = time.time()

    inf_time = AverageMeter()
    nms_time = AverageMeter()

    # ── video writer ──────────────────────────────────────
    fourcc    = cv2.VideoWriter_fourcc(*'mp4v')
    vid_writer = None

    # ── main loop ─────────────────────────────────────────
    for i, (path, img, img_det, vid_cap, shapes) in tqdm(
        enumerate(dataset), total=len(dataset)
    ):
        # ── tensor prep (exactly as demo2.py) ─────────────
        img = transform(img).to(device)
        img = img.half() if half else img.float()
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # ── inference ─────────────────────────────────────
        t1 = time_synchronized()
        det_out, da_seg_out, ll_seg_out = model(img)
        t2 = time_synchronized()
        inf_out, _ = det_out
        inf_time.update(t2 - t1, img.size(0))

        # ── NMS ───────────────────────────────────────────
        t3 = time_synchronized()
        det_pred = non_max_suppression(
            inf_out, conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres, classes=None, agnostic=False
        )
        t4 = time_synchronized()
        nms_time.update(t4 - t3, img.size(0))
        det = det_pred[0]

        _, _, height, width = img.shape

        # ── shapes unpacking (CRITICAL — same as demo2.py) ─
        pad_w, pad_h = shapes[1][1]
        pad_w = int(pad_w)
        pad_h = int(pad_h)
        ratio = shapes[1][0][1]

        # ── drivable area mask ────────────────────────────
        da_predict = da_seg_out[
            :, :,
            pad_h:(height - pad_h),
            pad_w:(width  - pad_w)
        ]
        da_seg_mask = torch.nn.functional.interpolate(
            da_predict, scale_factor=int(1 / ratio), mode='bilinear'
        )
        _, da_seg_mask = torch.max(da_seg_mask, 1)
        da_seg_mask = da_seg_mask.int().squeeze().cpu().numpy()

        # ── lane line mask ────────────────────────────────
        ll_predict = ll_seg_out[
            :, :,
            pad_h:(height - pad_h),
            pad_w:(width  - pad_w)
        ]
        ll_seg_mask = torch.nn.functional.interpolate(
            ll_predict, scale_factor=int(1 / ratio), mode='bilinear'
        )
        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()

        # ── resize masks to display frame ─────────────────
        da_seg_mask = cv2.resize(
            da_seg_mask.astype(np.uint8),
            (img_det.shape[1], img_det.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
        ll_seg_mask = cv2.resize(
            ll_seg_mask.astype(np.uint8),
            (img_det.shape[1], img_det.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        # ── YOLOP seg overlay (show_seg_result) ───────────
        img_det = show_seg_result(
            img_det, (da_seg_mask, ll_seg_mask),
            None, None, is_demo=True
        )

        # ── object detection boxes ────────────────────────
        if len(det):
            det[:, :4] = scale_coords(
                img.shape[2:], det[:, :4], img_det.shape
            ).round()
            for *xyxy, conf, cls in reversed(det):
                label = f'{names[int(cls)]} {conf:.2f}'
                plot_one_box(xyxy, img_det, label=label,
                             color=colors[int(cls)], line_thickness=2)

        # ── steering calculation ──────────────────────────
        result = compute_steering(ll_seg_mask)

        if result is not None:
            angle, direction, offset, lane_cx, dir_color = result

            # Lane centre dot
            h_f, w_f = img_det.shape[:2]
            cv2.circle(img_det, (lane_cx, h_f - 60), 12, (0, 255, 0), -1)

            # Curved predicted path
            img_det = draw_curved_path(img_det, angle)

            # HUD
            draw_steering_hud(img_det, angle, direction, offset, dir_color)

        else:
            # No lane
            h_f, w_f = img_det.shape[:2]
            overlay = img_det.copy()
            cv2.rectangle(overlay, (20, 20), (300, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, img_det, 0.55, 0, img_det)
            cv2.putText(img_det, "Lane Not Detected",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # ── write output video ────────────────────────────
        if vid_writer is None:
            fps = vid_cap.get(cv2.CAP_PROP_FPS) if (vid_cap and hasattr(vid_cap, 'get')) else 30
            h_o, w_o = img_det.shape[:2]
            save_path = os.path.join(opt.save_dir, 'output_steering.mp4')
            vid_writer = cv2.VideoWriter(save_path, fourcc, fps, (w_o, h_o))
            print(f"[INFO] Saving to: {save_path}  ({w_o}x{h_o} @ {fps:.0f}fps)")

        vid_writer.write(img_det)

        # ── display ───────────────────────────────────────
        cv2.imshow("YOLOP Steering", img_det)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quit.")
            break

    # ── cleanup ───────────────────────────────────────────
    if vid_writer:
        vid_writer.release()
    cv2.destroyAllWindows()

    print(f'\n[DONE] ({time.time() - t0:.1f}s)')
    print(f'Inf avg: {inf_time.avg:.4f}s  |  NMS avg: {nms_time.avg:.4f}s')


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights',    nargs='+', type=str, default='weights/End-to-end.pth')
    parser.add_argument('--source',     type=str,  default='road.mp4')
    parser.add_argument('--img-size',   type=int,  default=640)
    parser.add_argument('--conf-thres', type=float,default=0.25)
    parser.add_argument('--iou-thres',  type=float,default=0.45)
    parser.add_argument('--device',     default='cpu')
    parser.add_argument('--save-dir',   type=str,  default='inference/output')
    opt = parser.parse_args()

    with torch.no_grad():
        detect(cfg, opt)
