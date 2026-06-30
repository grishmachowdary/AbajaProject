# =============================================================================
# aBAJA SAEINDIA — AUTONOMOUS DRIVE ASSISTANT
# Competition: Autonomous BAJA SAE India (aBAJA) at ARAI, Pune
#
# Capabilities:
#   - Lane detection (YOLOP segmentation + OpenCV fallback)
#   - Steering angle from lane geometry with temporal smoothing
#   - Object detection: vehicles, persons, bicycles, barricades, cones, trees
#   - Obstacle avoidance: centre-zone blocking → DODGE LEFT / DODGE RIGHT
#   - Drivable area overlay
#   - Full competition HUD with angle, offset, direction, FPS, warnings
#
# Run:  python tools/demo_drive.py --source 0 --weights weights/End-to-end.pth
# =============================================================================

import argparse
import os
import sys
import time
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from numpy import random

from lib.config import cfg
from lib.core.function import AverageMeter
from lib.core.general import non_max_suppression, scale_coords
from lib.dataset import LoadImages, LoadStreams
from lib.models import get_net
from lib.utils import show_seg_result
from lib.utils.utils import create_logger, select_device, time_synchronized

# =============================================================================
# COMPETITION TUNING CONSTANTS
# =============================================================================

# Minimum lane pixels in ROI to trust steering output
MIN_LANE_PX = 180

# Bottom fraction of frame used as lane ROI
LANE_ROI_START = 0.58

# Dead-band: angles within ±STRAIGHT_THRESH are "STRAIGHT"
STRAIGHT_THRESH_DEG = 3.0

# Temporal smoothing window for steering angle
ANGLE_SMOOTH_N = 7

# How many degrees per frame change counts as a "turn approaching" warning
TURN_APPROACH_DELTA = 2.5

# Centre danger zone width (fraction of frame)
CENTRE_ZONE = 0.32

# Obstacle must be in bottom fraction of frame to trigger avoidance
OBS_MIN_Y_FRAC = 0.35

# Object colours by category (BGR)
CLASS_COLORS = {
    "person":       (0,  140, 255),   # orange
    "bicycle":      (0,  255, 255),   # yellow
    "car":          (0,   0,  220),   # red
    "motorcycle":   (0,   60, 255),   # red-orange
    "bus":          (0,   0,  180),   # dark red
    "truck":        (0,   0,  160),   # darker red
    "cone":         (30, 140, 255),   # amber
    "barricade":    (180,  0, 255),   # purple
    "tree":         (0,  120,   0),   # dark green
    "stop sign":    (0,   0,  128),   # maroon
    "default":      (220, 220, 220),  # grey
}

# =============================================================================
# LANE STEERING ENGINE
# =============================================================================

_angle_buf   = deque(maxlen=ANGLE_SMOOTH_N)
_prev_angle  = 0.0   # last frame's smoothed angle — used for turn-approach detection


def _smooth(angle):
    _angle_buf.append(angle)
    return sum(_angle_buf) / len(_angle_buf)


def _cluster_split(xs, ys):
    """
    Split lane pixels into left/right clusters without assuming the midpoint
    divides them.  Uses the x-histogram valley between two pixel groups.
    Falls back to frame midpoint split if no clear valley is found.
    Works correctly even when both lanes have drifted to one side of the frame
    (curved road approaching a turn).
    """
    if len(xs) < 20:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Build a smoothed x-histogram
    x_min, x_max = int(xs.min()), int(xs.max())
    span = max(x_max - x_min, 1)
    bins = max(span // 4, 10)
    hist, edges = np.histogram(xs, bins=bins)
    hist_smooth = np.convolve(hist, np.ones(3) / 3, mode='same')

    # Find valley (minimum) between the two tallest peaks
    peaks = []
    for i in range(1, len(hist_smooth) - 1):
        if hist_smooth[i] >= hist_smooth[i-1] and hist_smooth[i] >= hist_smooth[i+1]:
            peaks.append((hist_smooth[i], i))
    peaks.sort(reverse=True)

    if len(peaks) >= 2:
        # Valley between the two biggest peaks
        p1, p2  = sorted([peaks[0][1], peaks[1][1]])
        valley  = p1 + int(np.argmin(hist_smooth[p1:p2 + 1]))
        split_x = int(edges[valley])
    else:
        # No clear bimodal distribution — fall back to frame midpoint
        split_x = int((x_min + x_max) / 2)

    mask_l = xs < split_x
    mask_r = xs >= split_x
    return xs[mask_l], ys[mask_l], xs[mask_r], ys[mask_r]


def compute_steering(ll_mask):
    """
    Computes steering angle from YOLOP lane-line mask.

    Improvements over naive midpoint split:
    - Uses histogram valley to correctly split left/right even on curved roads
      where both lanes drift to one side of the frame.
    - Looks at two ROI slices (near + far) to detect an approaching turn
      before the vehicle is already in it.
    - Tighter dead-band (3°) for earlier response.
    - Reports 'TURN AHEAD' when the angle is changing quickly.

    Returns dict or None if not enough lane pixels.
    """
    global _prev_angle

    h, w  = ll_mask.shape
    roi_y0 = int(h * LANE_ROI_START)
    roi    = ll_mask[roi_y0:, :]
    ys, xs = np.where(roi > 0)

    if len(xs) < MIN_LANE_PX:
        _prev_angle = 0.0
        return None

    # ── Correct left/right split via histogram clustering ──────────────────
    lx, ly, rx, ry = _cluster_split(xs, ys)

    lfit = np.polyfit(ly, lx, 2) if len(lx) >= 40 else None
    rfit = np.polyfit(ry, rx, 2) if len(rx) >= 40 else None

    y_bot = roi.shape[0] - 1

    if lfit is not None and rfit is not None:
        lx_bot  = np.polyval(lfit, y_bot)
        rx_bot  = np.polyval(rfit, y_bot)
        lane_cx = int((lx_bot + rx_bot) / 2)
    elif lfit is not None:
        lane_cx = int(np.polyval(lfit, y_bot) + w * 0.18)
    elif rfit is not None:
        lane_cx = int(np.polyval(rfit, y_bot) - w * 0.18)
    else:
        return None

    # ── Steering angle from bottom of ROI ──────────────────────────────────
    offset    = lane_cx - (w // 2)
    lookahead = h * (1.0 - LANE_ROI_START) * 0.85
    raw_angle = np.degrees(np.arctan2(offset, lookahead))
    angle     = _smooth(raw_angle)

    # ── Turn-approach: look at the UPPER half of ROI separately ────────────
    # If the far-lane centre is already shifting while near-lane looks straight,
    # we are approaching a turn — warn early.
    roi_mid  = roi.shape[0] // 2
    ys_far, xs_far = np.where(roi[:roi_mid, :] > 0)   # upper (farther) slice

    turn_ahead = False
    far_direction = None
    if len(xs_far) >= 60:
        lxf, lyf, rxf, ryf = _cluster_split(xs_far, ys_far)
        lfit_f = np.polyfit(lyf, lxf, 2) if len(lxf) >= 20 else None
        rfit_f = np.polyfit(ryf, rxf, 2) if len(rxf) >= 20 else None
        y_top  = 0
        if lfit_f is not None and rfit_f is not None:
            far_cx  = int((np.polyval(lfit_f, y_top) + np.polyval(rfit_f, y_top)) / 2)
        elif lfit_f is not None:
            far_cx  = int(np.polyval(lfit_f, y_top) + w * 0.18)
        elif rfit_f is not None:
            far_cx  = int(np.polyval(rfit_f, y_top) - w * 0.18)
        else:
            far_cx  = w // 2

        far_offset = far_cx - (w // 2)
        far_angle  = np.degrees(np.arctan2(far_offset, lookahead * 0.5))

        # Turn is approaching if far angle disagrees significantly with near angle
        if abs(far_angle) > abs(angle) + 4 and abs(far_angle) > STRAIGHT_THRESH_DEG:
            turn_ahead    = True
            far_direction = "TURN LEFT AHEAD" if far_angle < 0 else "TURN RIGHT AHEAD"

    # ── Rate-of-change detection ────────────────────────────────────────────
    delta = angle - _prev_angle
    if not turn_ahead and abs(delta) > TURN_APPROACH_DELTA:
        turn_ahead    = True
        far_direction = "TURN LEFT AHEAD" if delta < 0 else "TURN RIGHT AHEAD"

    _prev_angle = angle

    # ── Primary direction ───────────────────────────────────────────────────
    if angle > STRAIGHT_THRESH_DEG:
        direction, dcol = "GO  RIGHT", (0, 60, 255)
    elif angle < -STRAIGHT_THRESH_DEG:
        direction, dcol = "GO  LEFT",  (255, 60, 0)
    else:
        direction, dcol = "STRAIGHT",  (0, 210, 0)

    return {
        "angle":        angle,
        "offset":       offset,
        "direction":    direction,
        "dcol":         dcol,
        "lane_cx":      lane_cx,
        "lfit":         lfit,
        "rfit":         rfit,
        "roi_y0":       roi_y0,
        "turn_ahead":   turn_ahead,
        "far_direction": far_direction,
    }


# =============================================================================
# OBSTACLE AVOIDANCE ENGINE
# =============================================================================

def compute_obstacle_advice(detections, fw, fh):
    """
    detections: list of (x1,y1,x2,y2, conf, label_str)
    Returns dict: blocked, dodge, dcol
    """
    zone_l = int(fw * (0.5 - CENTRE_ZONE / 2))
    zone_r = int(fw * (0.5 + CENTRE_ZONE / 2))
    min_y  = int(fh * OBS_MIN_Y_FRAC)

    threats = [d for d in detections
               if (d[1] + d[3]) // 2 >= min_y           # low enough in frame
               and zone_l <= (d[0] + d[2]) // 2 <= zone_r]  # in centre zone

    if not threats:
        return {"blocked": False, "dodge": None, "dcol": None}

    # Largest threat by box area
    threat = max(threats, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
    cx = (threat[0] + threat[2]) // 2

    if (fw - cx) >= cx:
        dodge, dcol = "DODGE RIGHT", (0, 60, 255)
    else:
        dodge, dcol = "DODGE LEFT",  (255, 60, 0)

    return {"blocked": True, "dodge": dodge, "dcol": dcol, "threat": threat}


# =============================================================================
# OPENCV LANE FALLBACK (for faded / unmarked Indian road markings)
# =============================================================================

def opencv_edges(frame):
    """
    Returns ROI-masked Canny edge image for Hough lane detection.
    Uses CLAHE + HLS colour masking tuned for Indian roads.
    """
    hls  = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    l_ch = hls[:, :, 1]

    # CLAHE on L channel to fight shadows & glare
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l_ch)

    # White mask
    white  = cv2.inRange(hls, np.array([0, 165, 0]),  np.array([255, 255, 255]))
    # Yellow mask — wide tolerance for faded yellow
    yellow = cv2.inRange(hls, np.array([10, 25, 70]), np.array([42, 210, 255]))
    # High-brightness via CLAHE
    _, bright = cv2.threshold(l_eq, 205, 255, cv2.THRESH_BINARY)

    combined = cv2.bitwise_or(cv2.bitwise_or(white, yellow), bright)
    blurred  = cv2.GaussianBlur(combined, (7, 7), 0)
    edges    = cv2.Canny(blurred, 35, 120)

    h, w = edges.shape
    roi_pts = np.array([[
        (int(w * 0.02), h),
        (int(w * 0.40), int(h * 0.52)),
        (int(w * 0.60), int(h * 0.52)),
        (int(w * 0.98), h),
    ]], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, roi_pts, 255)
    return cv2.bitwise_and(edges, mask)


def draw_opencv_lanes(frame, edges):
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=45, minLineLength=45, maxLineGap=110)
    if lines is None:
        return frame
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        if x2 == x1:
            continue
        s = (y2 - y1) / (x2 - x1)
        if abs(s) < 0.28 or abs(s) > 6.5:
            continue
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)
    return frame


# =============================================================================
# VISUALISATION HELPERS
# =============================================================================

def draw_lane_curves(frame, steer):
    """Draw fitted polynomial curves for left/right lanes."""
    h, w    = frame.shape[:2]
    roi_y0  = steer["roi_y0"]
    y_range = np.linspace(0, h - roi_y0 - 1, 45, dtype=int)

    for key, col in [("lfit", (255, 100, 30)), ("rfit", (30, 100, 255))]:
        fit = steer.get(key)
        if fit is None:
            continue
        pts = []
        for y in y_range:
            x = int(np.polyval(fit, y))
            if 0 <= x < w:
                pts.append((x, y + roi_y0))
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], col, 2, cv2.LINE_AA)


def draw_path_arrow(frame, angle, lane_cx):
    """Draw a colour-gradient curved path arrow from vehicle nose."""
    h, w   = frame.shape[:2]
    base_x = w // 2
    curve  = angle / 40.0
    pts    = []
    for i in range(1, 28):
        y = h - i * 16
        x = int(base_x + curve * (i ** 2) * 0.95)
        if 0 <= x < w and 0 <= y < h:
            pts.append((x, y))

    n = max(len(pts) - 1, 1)
    for i in range(len(pts) - 1):
        t   = i / n
        col = (int(0 + 0 * t), int(255), int(255 * (1 - t)))
        cv2.line(frame, pts[i], pts[i + 1], col, 3, cv2.LINE_AA)

    # Lane-centre dot
    cv2.circle(frame, (lane_cx, h - 45), 9, (0, 255, 100), -1)


def draw_detection_box(frame, x1, y1, x2, y2, label, color):
    """Draw a labelled bounding box with filled label background."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(frame, (x1, y1 - th - 7), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, steer, obs, fps):
    """Render HUD panel: steering info, obstacle warning, FPS."""
    h, w = frame.shape[:2]

    # ── Left panel background ──
    panel_h = 215
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (375, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.52, frame, 0.48, 0, frame)

    # ── Steering data ──
    if steer:
        angle_txt = f"Angle  : {steer['angle']:+.1f} deg"
        offset_txt = f"Offset : {steer['offset']:+.0f} px"
        cv2.putText(frame, angle_txt,
                    (22, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 255, 80), 2, cv2.LINE_AA)
        cv2.putText(frame, offset_txt,
                    (22, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (160, 230, 0), 2, cv2.LINE_AA)
        # Steering-wheel icon: simple arc
        sw_cx, sw_cy, sw_r = 310, 60, 40
        cv2.circle(frame, (sw_cx, sw_cy), sw_r, (80, 80, 80), 2)
        cv2.circle(frame, (sw_cx, sw_cy), 4,    (200, 200, 200), -1)
        # Needle rotated by angle
        rad = np.radians(-steer["angle"] + 90)
        nx  = int(sw_cx + sw_r * 0.75 * np.cos(rad))
        ny  = int(sw_cy - sw_r * 0.75 * np.sin(rad))
        cv2.line(frame, (sw_cx, sw_cy), (nx, ny), steer["dcol"], 3, cv2.LINE_AA)

        # Direction text
        cv2.putText(frame, steer["direction"],
                    (22, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.20, steer["dcol"], 3, cv2.LINE_AA)
    else:
        cv2.putText(frame, "LANE NOT DETECTED",
                    (22, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA)

    # ── Obstacle warning banner (bottom-centre) ──
    if obs["blocked"]:
        bw, bh = 460, 70
        bx = (w - bw) // 2
        by = h - bh - 12
        ov2 = frame.copy()
        cv2.rectangle(ov2, (bx, by), (bx + bw, by + bh), (20, 20, 20), -1)
        cv2.addWeighted(ov2, 0.60, frame, 0.40, 0, frame)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), obs["dcol"], 2, cv2.LINE_AA)
        cv2.putText(frame,
                    f"  OBSTACLE AHEAD  —  {obs['dodge']}  ",
                    (bx + 12, by + bh - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, obs["dcol"], 3, cv2.LINE_AA)

    # ── Turn-ahead warning (top-right, yellow) ──
    if steer and steer.get("turn_ahead") and not obs["blocked"]:
        tw, th_b = 380, 55
        tx = w - tw - 10
        ty = 10
        ov3 = frame.copy()
        cv2.rectangle(ov3, (tx, ty), (tx + tw, ty + th_b), (20, 20, 20), -1)
        cv2.addWeighted(ov3, 0.55, frame, 0.45, 0, frame)
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th_b), (0, 215, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, steer["far_direction"],
                    (tx + 12, ty + th_b - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 215, 255), 2, cv2.LINE_AA)

    # ── Vehicle centre-line ──
    cv2.line(frame, (w // 2, h), (w // 2, h - 130), (255, 0, 255), 2, cv2.LINE_AA)

    # ── FPS (top-right) ──
    cv2.putText(frame, f"FPS {fps:.1f}",
                (w - 115, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 200, 200), 2)

    # ── aBAJA watermark ──
    cv2.putText(frame, "aBAJA SAEINDIA",
                (w - 210, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 120, 120), 1)


# =============================================================================
# MAIN DETECT LOOP
# =============================================================================

def detect(cfg, opt):
    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'abaja')
    device = select_device(logger, opt.device)
    half   = device.type != 'cpu'

    # ── Model ────────────────────────────────────────────────────────────────
    model        = get_net(cfg)
    weights_path = opt.weights[0] if isinstance(opt.weights, list) else opt.weights
    checkpoint   = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    if half:
        model.half()
    model.eval()
    print(f"[aBAJA] Model loaded: {weights_path}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    is_cam = str(opt.source).isnumeric()
    if is_cam:
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)

    names  = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(names))]

    # Warm-up
    dummy = torch.zeros((1, 3, opt.img_size, opt.img_size), device=device)
    if device.type != 'cpu':
        _ = model(dummy.half() if half else dummy)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    inf_t   = AverageMeter()
    nms_t   = AverageMeter()

    os.makedirs(opt.save_dir, exist_ok=True)
    vid_writer  = None
    fps_display = 0.0
    fps_clock   = time.time()
    fc          = 0

    print(f"[aBAJA] Source: {opt.source}  |  Press Q to quit\n")

    for _, (path, img, img_det, vid_cap, shapes) in enumerate(dataset):

        # ── Tensor prep ──────────────────────────────────────────────────────
        img_t = transform(img).to(device)
        img_t = img_t.half() if half else img_t.float()
        if img_t.ndimension() == 3:
            img_t = img_t.unsqueeze(0)

        # ── Inference ────────────────────────────────────────────────────────
        t1 = time_synchronized()
        det_out, da_seg_out, ll_seg_out = model(img_t)
        t2 = time_synchronized()
        inf_out, _ = det_out
        inf_t.update(t2 - t1, img_t.size(0))

        # ── NMS ──────────────────────────────────────────────────────────────
        t3 = time_synchronized()
        det_pred = non_max_suppression(
            inf_out,
            conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres,
            classes=None,
            agnostic=False,
        )
        t4 = time_synchronized()
        nms_t.update(t4 - t3, img_t.size(0))
        det = det_pred[0]

        _, _, H, W = img_t.shape
        pad_w, pad_h = shapes[1][1]
        pad_w, pad_h = int(pad_w), int(pad_h)
        ratio = shapes[1][0][1]

        # ── Seg masks ────────────────────────────────────────────────────────
        def extract_mask(seg_out):
            crop    = seg_out[:, :, pad_h:(H - pad_h), pad_w:(W - pad_w)]
            up      = torch.nn.functional.interpolate(
                crop, scale_factor=int(1 / ratio), mode='bilinear')
            _, mask = torch.max(up, 1)
            return mask.int().squeeze().cpu().numpy().astype(np.uint8)

        da_mask = extract_mask(da_seg_out)
        ll_mask = extract_mask(ll_seg_out)

        dh, dw = img_det.shape[:2]
        da_mask = cv2.resize(da_mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
        ll_mask = cv2.resize(ll_mask, (dw, dh), interpolation=cv2.INTER_NEAREST)

        # ── YOLOP overlay (drivable=green, lane=red) ─────────────────────────
        img_det = show_seg_result(
            img_det, (da_mask, ll_mask), None, None, is_demo=True)

        # ── OpenCV lane fallback ─────────────────────────────────────────────
        edges   = opencv_edges(img_det)
        img_det = draw_opencv_lanes(img_det, edges)

        # ── Object detection ─────────────────────────────────────────────────
        detections = []   # (x1,y1,x2,y2,conf,label)

        if len(det):
            det[:, :4] = scale_coords(img_t.shape[2:], det[:, :4], img_det.shape).round()
            for *xyxy, conf, cls_idx in reversed(det):
                x1, y1 = int(xyxy[0]), int(xyxy[1])
                x2, y2 = int(xyxy[2]), int(xyxy[3])
                label  = names[int(cls_idx)]
                txt    = f"{label} {conf:.2f}"
                col    = CLASS_COLORS.get(label.lower(), CLASS_COLORS["default"])
                draw_detection_box(img_det, x1, y1, x2, y2, txt, col)
                detections.append((x1, y1, x2, y2, float(conf), label))

        # ── Steering computation ─────────────────────────────────────────────
        steer = compute_steering(ll_mask)
        if steer:
            draw_lane_curves(img_det, steer)
            draw_path_arrow(img_det, steer["angle"], steer["lane_cx"])

        # ── Obstacle advice ──────────────────────────────────────────────────
        obs = compute_obstacle_advice(detections, dw, dh)

        # ── FPS ──────────────────────────────────────────────────────────────
        fc += 1
        if fc % 12 == 0:
            fps_display = 12.0 / (time.time() - fps_clock + 1e-9)
            fps_clock   = time.time()

        # ── HUD ──────────────────────────────────────────────────────────────
        draw_hud(img_det, steer, obs, fps_display)

        # ── Display ──────────────────────────────────────────────────────────
        cv2.imshow("aBAJA — Drive Assistant", img_det)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[aBAJA] Quit by user.")
            break

        # ── Save ─────────────────────────────────────────────────────────────
        if opt.save_output:
            if vid_writer is None:
                cap_fps = vid_cap.get(cv2.CAP_PROP_FPS) if (
                    vid_cap and hasattr(vid_cap, 'get')) else 25
                if cap_fps <= 0:
                    cap_fps = 25
                sp = os.path.join(opt.save_dir, "abaja_output.mp4")
                vid_writer = cv2.VideoWriter(
                    sp,
                    cv2.VideoWriter_fourcc(*'mp4v'),
                    cap_fps, (dw, dh))
                print(f"[aBAJA] Saving → {sp}")
            vid_writer.write(img_det)

    if vid_writer:
        vid_writer.release()
    cv2.destroyAllWindows()

    print(f"\n[aBAJA] Done")
    print(f"  Inference  : {inf_t.avg * 1000:.1f} ms/frame")
    print(f"  NMS        : {nms_t.avg * 1000:.1f} ms/frame")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="aBAJA SAEINDIA — Drive Assistant")

    ap.add_argument("--weights",
                    nargs="+", type=str,
                    default="weights/End-to-end.pth",
                    help="Model weights (.pth)")

    ap.add_argument("--source",
                    type=str, default="0",
                    help="'0' = webcam, or path to video/image folder")

    ap.add_argument("--img-size",
                    type=int, default=640,
                    help="Inference resolution (320 for speed, 640 for accuracy)")

    ap.add_argument("--conf-thres",
                    type=float, default=0.28,
                    help="Detection confidence threshold")

    ap.add_argument("--iou-thres",
                    type=float, default=0.45,
                    help="NMS IOU threshold")

    ap.add_argument("--device",
                    type=str, default="cpu",
                    help="Device: 'cpu' or '0' (GPU)")

    ap.add_argument("--save-dir",
                    type=str, default="inference/abaja_output",
                    help="Output video save directory")

    ap.add_argument("--save-output",
                    action="store_true",
                    help="Write annotated video to --save-dir")

    opt = ap.parse_args()

    with torch.no_grad():
        detect(cfg, opt)
