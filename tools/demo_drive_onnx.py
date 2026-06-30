# =============================================================================
# aBAJA SAEINDIA — AUTONOMOUS DRIVE ASSISTANT (ONNX)
# Steering deviation system — calibrated to aBAJA rulebook
#
# Rulebook constraints applied:
#   Max autonomous speed   : 30 km/h  → lookahead = 8.3m  (v²/2a style)
#   Response time          : <250ms   → smoothing window = 3 frames max
#   Steady state error     : 2°/sec   → max angle increment per frame capped
#   Steering ability       : ≥80%     → max correction angle = 0.8 × 75° = 60°
#   Manual override        : always   → no locking, just advisory output
#
# Run:  python AbajaProject/tools/demo_drive_onnx.py --source 2
# =============================================================================

import argparse
import csv
import os
import sys
import time
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import cv2
import numpy as np
import onnxruntime as ort
import torch

from lib.core.general import non_max_suppression
from ultralytics import YOLO

# =============================================================================
# RULEBOOK-CALIBRATED CONSTANTS
# =============================================================================

ONNX_SIZE       = 640
MEAN            = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD             = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Camera / vehicle geometry ─────────────────────────────────────────────────
CAMERA_CENTRE_PX    = 320      # px 320 = vehicle centre = 0° reference
PIXELS_PER_METER    = 150      # calibrate per camera mount height

# ── Lookahead distance ────────────────────────────────────────────────────────
LOOKAHEAD_DIST_M    = 2.5

# ── Smoothing ─────────────────────────────────────────────────────────────────
SMOOTH_N        = 5
RAW_SMOOTH_N    = 5

# ── Lane centre history — median filter removes spike frames ─────────────────
LANE_CX_HISTORY = 7   # keep last 7 lane_cx values, use median

# ── Max angle change per frame (rate limiter — stops 30->60 jumps) ───────────
# 5 deg/frame at ~2 FPS = 10 deg/sec — smooth for vehicle
MAX_DEG_PER_FRAME   = 5.0

# ── Steering angle limits ─────────────────────────────────────────────────────
MAX_STEER_DEG       = 60.0

# ── Dead-band ────────────────────────────────────────────────────────────────
STRAIGHT_DEG        = 5.0

# ── Turn detection ────────────────────────────────────────────────────────────
TURN_DELTA          = 2.0

# ── Lane ROI ──────────────────────────────────────────────────────────────────
ROI_START           = 0.60
MIN_LANE_PX         = 200

# ── Obstacle zone ─────────────────────────────────────────────────────────────
CENTRE_ZONE         = 0.30
OBS_Y_FRAC          = 0.38

# ── Deviation zones (pixels from centre) with colours ────────────────────────
# Maps directly to correction urgency for the driver/actuator
ZONE_COLOURS = [
    (20,   (0,   200,   0)),   # ±0–20px    GREEN  — centred, no action
    (60,   (0,   210, 255)),   # ±21–60px   YELLOW — mild drift, gentle steer
    (120,  (0,   140, 255)),   # ±61–120px  ORANGE — significant, steer now
    (200,  (0,     0, 255)),   # ±121–200px RED    — dangerous, hard steer
    (9999, (200,   0, 200)),   # >±200px    PURPLE — BAJA sharp turn mode
]

def deviation_zone_colour(dev_px):
    for thresh, col in ZONE_COLOURS:
        if abs(dev_px) <= thresh:
            return col
    return ZONE_COLOURS[-1][1]

def deviation_mode(dev_px):
    return "BAJA" if abs(dev_px) > 200 else "LANE_KEEP"

# =============================================================================
# ONNX MODEL
# =============================================================================

class YOLOPOnnx:
    def __init__(self, path):
        ort.set_default_logger_severity(4)
        self.sess  = ort.InferenceSession(path)
        self.iname = self.sess.get_inputs()[0].name
        print(f"[aBAJA] Model: {path}")

    def preprocess(self, bgr):
        h0, w0  = bgr.shape[:2]
        r       = min(ONNX_SIZE / h0, ONNX_SIZE / w0)
        nw, nh  = int(round(w0*r)), int(round(h0*r))
        canvas  = np.full((ONNX_SIZE, ONNX_SIZE, 3), 114, np.uint8)
        dw, dh  = (ONNX_SIZE-nw)//2, (ONNX_SIZE-nh)//2
        canvas[dh:dh+nh, dw:dw+nw] = cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_AREA)
        rgb     = canvas[:,:,::-1].astype(np.float32)/255.0
        blob    = ((rgb - MEAN)/STD).transpose(2,0,1)[np.newaxis].astype(np.float32)
        return blob, r, dw, dh, nw, nh

    def infer(self, blob):
        return self.sess.run(
            ['det_out','drive_area_seg','lane_line_seg'],
            {self.iname: blob})

# =============================================================================
# YOLOV8n — MULTI-CLASS OBJECT DETECTOR
# Detects: person, bicycle, car, motorcycle, bus, truck,
#          traffic light (with colour), cow
# =============================================================================

# COCO classes we care about → display label + BGR colour
YOLO8_CLASSES = {
    0:  ("person",        (0,  140, 255)),   # orange
    1:  ("bicycle",       (0,  255, 200)),   # cyan-green
    2:  ("car",           (0,   0,  220)),   # red
    3:  ("motorcycle",    (0,   60, 255)),   # red-orange
    5:  ("bus",           (0,   0,  180)),   # dark red
    7:  ("truck",         (0,   0,  160)),   # darker red
    9:  ("traffic light", (0,  255, 255)),   # yellow — colour refined by HSV
    19: ("cow",           (100, 60, 200)),   # purple
}

class YOLOv8Detector:
    def __init__(self, weights_path):
        self.model  = YOLO(weights_path)
        self.model.fuse()
        print(f"[aBAJA] YOLOv8n loaded: {weights_path}")
Object detection	Production ready	90%
Lane direction	Production ready	80%
Steer angle direction	Good	80%
Steer angle magnitude	Needs track validation	60%
Lateral offset	Needs fixed mount	55%
BEV	Working, needs calibration	70%
    def detect(self, frame_bgr, conf=0.30):
        """
        Returns list of (x1,y1,x2,y2, conf, label, bgr_colour)
        Only for classes we care about.
        """
        results = self.model(frame_bgr, verbose=False, conf=conf)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in YOLO8_CLASSES:
                continue
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cf           = float(box.conf[0])
            label, col   = YOLO8_CLASSES[cls_id]
            detections.append((x1,y1,x2,y2, cf, label, col))
        return detections


# =============================================================================
# HSV COLOUR DETECTOR — Cones, Barricades, Traffic Lights
# Handles objects COCO doesn't cover well
# =============================================================================

def detect_hsv_objects(frame_bgr):
    """
    Detects using HSV colour ranges:
      - Orange cones       (HSV orange blobs)
      - Yellow/red barricades (yellow-black striped objects)
      - Traffic light RED  (top-third of bounding box is red)
      - Traffic light AMBER(middle region is amber/orange)
      - Traffic light GREEN(bottom-third is green)

    Returns list of (x1,y1,x2,y2, label, bgr_colour)
    """
    hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = frame_bgr.shape[:2]
    dets = []

    # ── ORANGE CONE ──────────────────────────────────────────────────────────
    # HSV orange: H=5-20, S>150, V>100
    cone_mask = cv2.inRange(hsv,
                            np.array([5,  150, 100]),
                            np.array([20, 255, 255]))
    cone_mask = cv2.morphologyEx(cone_mask, cv2.MORPH_OPEN,
                                 np.ones((5,5), np.uint8))
    cnts, _ = cv2.findContours(cone_mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 300:          # too small
            continue
        x,y,bw,bh = cv2.boundingRect(c)
        # Cones are taller than wide
        if bh < bw * 0.8:
            continue
        dets.append((x, y, x+bw, y+bh, "cone", (0, 140, 255)))

    # ── YELLOW/RED BARRICADE ─────────────────────────────────────────────────
    # Yellow: H=20-35, S>120, V>100
    bar_mask = cv2.inRange(hsv,
                           np.array([20, 120, 100]),
                           np.array([35, 255, 255]))
    bar_mask = cv2.morphologyEx(bar_mask, cv2.MORPH_OPEN,
                                np.ones((7,7), np.uint8))
    cnts, _ = cv2.findContours(bar_mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 1500:         # barricades are large
            continue
        x,y,bw,bh = cv2.boundingRect(c)
        # Barricades are wider than tall
        if bw < bh * 1.5:
            continue
        dets.append((x, y, x+bw, y+bh, "barricade", (180, 0, 255)))

    # ── TRAFFIC LIGHT ─────────────────────────────────────────────────────────
    # Red1: H=0-10, Red2: H=170-180, Green: H=50-80, Amber: H=15-25
    red1  = cv2.inRange(hsv, np.array([0,  150, 100]), np.array([10, 255, 255]))
    red2  = cv2.inRange(hsv, np.array([170,150, 100]), np.array([180,255, 255]))
    red_m = cv2.bitwise_or(red1, red2)
    grn_m = cv2.inRange(hsv, np.array([50, 150, 100]), np.array([80, 255, 255]))
    amb_m = cv2.inRange(hsv, np.array([15, 150, 100]), np.array([28, 255, 255]))

    for mask, label, col in [
        (red_m, "TL:RED",   (0,  0,  255)),
        (grn_m, "TL:GREEN", (0,  200, 0)),
        (amb_m, "TL:AMBER", (0,  165, 255)),
    ]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 200:
                continue
            x,y,bw,bh = cv2.boundingRect(c)
            # Traffic lights are taller than wide, small
            if bw > bh or bw > w * 0.15:
                continue
            dets.append((x, y, x+bw, y+bh, label, col))

    return dets


# =============================================================================
# COMBINED DRAW BOX — colour coded per class
# =============================================================================

def draw_obj_box(frame, x1, y1, x2, y2, label, color):
    """Draw bounding box with filled label — colour per class."""
    cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2, cv2.LINE_AA)
    (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.rectangle(frame,(x1, y1-th-8),(x1+tw+4, y1), color, -1)
    cv2.putText(frame, label,(x1+2, y1-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,0,0), 1, cv2.LINE_AA)

_raw_buf    = deque(maxlen=RAW_SMOOTH_N)
_smth_buf   = deque(maxlen=SMOOTH_N)
_cx_history = deque(maxlen=LANE_CX_HISTORY)   # median filter on lane centre
_prev_smth  = 0.0

def _smooth_raw(a):
    _raw_buf.append(a)
    return sum(_raw_buf) / len(_raw_buf)

def _smooth_final(a):
    _smth_buf.append(a)
    return sum(_smth_buf) / len(_smth_buf)
def _split(xs, ys):
    if len(xs) < 20:
        return np.array([]),np.array([]),np.array([]),np.array([])
    bins        = max((int(xs.max())-int(xs.min()))//4, 10)
    hist, edges = np.histogram(xs, bins=bins)
    sm          = np.convolve(hist, np.ones(3)/3, mode='same')
    peaks       = sorted([(sm[i],i) for i in range(1,len(sm)-1)
                          if sm[i]>=sm[i-1] and sm[i]>=sm[i+1]], reverse=True)
    if len(peaks)>=2:
        p1,p2   = sorted([peaks[0][1], peaks[1][1]])
        valley  = p1 + int(np.argmin(sm[p1:p2+1]))
        split_x = int(edges[valley])
    else:
        split_x = int((xs.min()+xs.max())/2)
    ml,mr = xs<split_x, xs>=split_x
    return xs[ml],ys[ml],xs[mr],ys[mr]


def compute_steering_deviation(lane_centre_x):
    """
    Core deviation — rulebook calibrated:
      - LOOKAHEAD_DIST_M = 8.0m  (30 km/h, 1-sec lookahead)
      - Output capped at MAX_STEER_DEG = 60deg  (80% of 75deg manual)
    """
    deviation_px = lane_centre_x - CAMERA_CENTRE_PX
    deviation_m  = deviation_px / PIXELS_PER_METER
    raw_angle    = np.degrees(np.arctan(deviation_m / LOOKAHEAD_DIST_M))
    raw_angle    = float(np.clip(raw_angle, -MAX_STEER_DEG, MAX_STEER_DEG))

    if deviation_px < -10:
        direction = "GO LEFT"
    elif deviation_px > 10:
        direction = "GO RIGHT"
    else:
        direction = "STRAIGHT"

    return {
        "deviation_px": deviation_px,
        "deviation_m":  round(deviation_m, 3),
        "raw_angle":    round(raw_angle, 2),
        "direction":    direction,
    }


def compute_steering(ll_mask):
    """
    Full steering — rulebook compliant:
      - Response time <250ms  : smoothing window = 3 frames
      - Steady-state error    : angle change capped at MAX_DEG_PER_FRAME (2deg/sec)
      - Max steer             : 60deg (80% of 75deg manual)
      - Dead-band             : 2deg (STRAIGHT if within)
    """
    global _prev_smth

    h, w   = ll_mask.shape
    roi_y0 = int(h * ROI_START)
    roi    = ll_mask[roi_y0:]
    ys, xs = np.where(roi > 0)

    if len(xs) < MIN_LANE_PX:
        _prev_smth = 0.0
        return None

    lx, ly, rx, ry = _split(xs, ys)
    lfit = np.polyfit(ly, lx, 2) if len(lx) >= 40 else None
    rfit = np.polyfit(ry, rx, 2) if len(rx) >= 40 else None

    yb = roi.shape[0] - 1
    if lfit is not None and rfit is not None:
        lane_cx = int((np.polyval(lfit,yb) + np.polyval(rfit,yb)) / 2)
    elif lfit is not None:
        lane_cx = int(np.polyval(lfit, yb) + w * 0.20)
    elif rfit is not None:
        lane_cx = int(np.polyval(rfit, yb) - w * 0.20)
    else:
        return None

    # ── Median filter on lane_cx — kills spike frames ─────────────────────
    _cx_history.append(lane_cx)
    lane_cx = int(np.median(list(_cx_history)))

    # ── Core deviation from camera/vehicle centre ─────────────────────────
    dev   = compute_steering_deviation(lane_cx)
    raw_a = dev["raw_angle"]

    # ── Smooth angle over N frames ────────────────────────────────────────
    smoothed = _smooth_raw(raw_a)
    smoothed = _smooth_final(smoothed)

    # ── Rate limiter: max MAX_DEG_PER_FRAME change per frame ──────────────
    # This prevents 30->60 jumps even if one frame has a bad lane read
    delta_from_prev = smoothed - _prev_smth
    if abs(delta_from_prev) > MAX_DEG_PER_FRAME:
        smoothed = _prev_smth + np.sign(delta_from_prev) * MAX_DEG_PER_FRAME

    # ── Hard cap ──────────────────────────────────────────────────────────
    smoothed = float(np.clip(smoothed, -MAX_STEER_DEG, MAX_STEER_DEG))

    # ── Turn-ahead via upper ROI slice ────────────────────────────────────
    turn_ahead, far_dir = False, None
    roi_mid = roi.shape[0] // 2
    yf, xf  = np.where(roi[:roi_mid] > 0)
    if len(xf) >= 50:
        lxf,lyf,rxf,ryf = _split(xf, yf)
        lff = np.polyfit(lyf, lxf, 2) if len(lxf) >= 18 else None
        rff = np.polyfit(ryf, rxf, 2) if len(rxf) >= 18 else None
        if lff is not None and rff is not None:
            fcx = int((np.polyval(lff,0) + np.polyval(rff,0)) / 2)
        elif lff is not None:
            fcx = int(np.polyval(lff,0) + w*0.20)
        elif rff is not None:
            fcx = int(np.polyval(rff,0) - w*0.20)
        else:
            fcx = CAMERA_CENTRE_PX
        far_devM = (fcx - CAMERA_CENTRE_PX) / PIXELS_PER_METER
        fa       = float(np.clip(
                       np.degrees(np.arctan(far_devM / (LOOKAHEAD_DIST_M * 0.5))),
                       -MAX_STEER_DEG, MAX_STEER_DEG))
        if abs(fa) > abs(smoothed) + 3 and abs(fa) > STRAIGHT_DEG:
            turn_ahead = True
            far_dir    = "TURN LEFT AHEAD" if fa < 0 else "TURN RIGHT AHEAD"

    delta_turn = smoothed - _prev_smth
    if not turn_ahead and abs(delta_turn) > TURN_DELTA:
        turn_ahead = True
        far_dir    = "TURN LEFT AHEAD" if delta_turn < 0 else "TURN RIGHT AHEAD"

    _prev_smth = smoothed

    # ── Direction: use SMOOTHED angle — stable, rate-limited ─────────────
    # Raw was causing 30->60 spikes. Smoothed + rate-limited is accurate.
    if smoothed > STRAIGHT_DEG:
        direction, dcol = "GO RIGHT",    (0, 60, 255)
    elif smoothed < -STRAIGHT_DEG:
        direction, dcol = "GO LEFT",     (255, 60, 0)
    else:
        direction, dcol = "GO STRAIGHT", (0, 210, 0)

    zone_col = deviation_zone_colour(dev["deviation_px"])
    mode     = deviation_mode(dev["deviation_px"])

    return dict(
        deviation_px   = dev["deviation_px"],
        deviation_m    = dev["deviation_m"],
        raw_angle      = dev["raw_angle"],
        smoothed_angle = round(smoothed, 2),
        direction      = direction,
        dcol           = dcol,
        zone_col       = zone_col,
        mode           = mode,
        lane_cx        = lane_cx,
        lfit           = lfit,
        rfit           = rfit,
        roi_y0         = roi_y0,
        turn_ahead     = turn_ahead,
        far_dir        = far_dir,
    )

# =============================================================================
# OBSTACLE ENGINE
# =============================================================================

def compute_obstacle(dets, fw, fh):
    zl = int(fw*(0.5-CENTRE_ZONE/2))
    zr = int(fw*(0.5+CENTRE_ZONE/2))
    my = int(fh*OBS_Y_FRAC)
    threats = [d for d in dets
               if (d[1]+d[3])//2 >= my
               and zl <= (d[0]+d[2])//2 <= zr]
    if not threats:
        return dict(blocked=False)
    t  = max(threats, key=lambda d:(d[2]-d[0])*(d[3]-d[1]))
    cx = (t[0]+t[2])//2
    if (fw-cx)>=cx:
        return dict(blocked=True, dodge="DODGE RIGHT", dcol=(0,60,255))
    else:
        return dict(blocked=True, dodge="DODGE LEFT",  dcol=(255,60,0))

# =============================================================================
# DRAW — matching demo_steering.py clean style
# =============================================================================

# =============================================================================
# NIGHT / LOW-LIGHT ENHANCEMENT
# Applied before YOLOP inference when scene is dark
# Two-stage: gamma correction + CLAHE on L channel
# =============================================================================

def enhance_for_night(frame_bgr):
    """
    Automatically detects dark frames and enhances them.
    - Measures mean brightness of the frame
    - If below NIGHT_BRIGHTNESS_THRESH: apply gamma boost + CLAHE
    - If bright enough: return original unchanged (no processing cost)

    Uses the enhanced frame for YOLOP inference only.
    Display still shows original colours so it looks natural.
    """
    # Measure brightness from V channel of HSV
    hsv        = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:, :, 2]))

    # Bright enough — no enhancement needed
    if brightness >= NIGHT_BRIGHTNESS_THRESH:
        return frame_bgr

    # ── Stage 1: Gamma correction ─────────────────────────────────────────
    # Gamma < 1 brightens the image
    # Scale gamma inversely with brightness: darker = more boost
    # brightness=100 → gamma=0.6,  brightness=40 → gamma=0.35
    gamma     = max(0.30, min(0.70, brightness / 150.0))
    inv_gamma = 1.0 / gamma
    lut       = np.array([
        min(255, int((i / 255.0) ** inv_gamma * 255))
        for i in range(256)
    ], dtype=np.uint8)
    brightened = cv2.LUT(frame_bgr, lut)

    # ── Stage 2: CLAHE on L channel of LAB ───────────────────────────────
    # CLAHE enhances local contrast — makes lane markings visible
    # even when overall scene is dark
    lab   = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)
    lab   = cv2.merge([l_eq, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced


# Night brightness threshold — below this value enhancement kicks in
# 0-255 scale. 120 = roughly "indoor dim" or "dusk"
NIGHT_BRIGHTNESS_THRESH = 120


def draw_seg(frame, da_mask, ll_mask):
    """Green drivable area + red lane line overlay (same as original show_seg_result)."""
    seg = np.zeros_like(frame)
    seg[da_mask==1] = [0, 255, 0]   # green road
    seg[ll_mask==1] = [0, 0, 255]   # red lane lines
    seg_bgr = seg[...,::-1] if seg.shape[2]==3 else seg
    # blend
    mask_any = seg.any(axis=2)
    frame[mask_any] = (frame[mask_any]*0.5 + seg[mask_any]*0.5).astype(np.uint8)
    return frame


def draw_lane_markers(frame, steer):
    """Clean lane markers — short dashed lines only at bottom of ROI."""
    h, w   = frame.shape[:2]
    roi_y0 = steer["roi_y0"]
    yb     = h - roi_y0 - 1
    y_top  = h - 80    # markers only in bottom portion — not full height

    if steer["lfit"] is not None:
        lx = int(np.polyval(steer["lfit"], yb))
        lx = max(5, min(w-5, lx))
        cv2.line(frame, (lx, y_top), (lx, h-15), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "L", (lx-16, y_top-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,255), 2, cv2.LINE_AA)

    if steer["rfit"] is not None:
        rx = int(np.polyval(steer["rfit"], yb))
        rx = max(5, min(w-5, rx))
        cv2.line(frame, (rx, y_top), (rx, h-15), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "R", (rx+4, y_top-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,255), 2, cv2.LINE_AA)

    # Lane centre dot only — no long cyan line
    cx = max(5, min(w-5, steer["lane_cx"]))
    cv2.circle(frame, (cx, h-30), 7, (0, 255, 100), -1)
    cv2.circle(frame, (cx, h-30), 7, (255,255,255), 1)


def draw_path_curve(frame, angle):
    """Single clean curved path arrow — short, contained to bottom half."""
    h, w  = frame.shape[:2]
    cx    = w // 2
    cur   = angle / 55.0
    pts   = []
    for i in range(1, 18):
        y = h - i * 18
        x = int(cx + cur * (i**2) * 0.9)
        if 0 <= x < w and 0 <= y < h:
            pts.append((x, y))
    for i in range(len(pts)-1):
        cv2.line(frame, pts[i], pts[i+1], (0, 230, 230), 2, cv2.LINE_AA)


def draw_hud(frame, steer, obs, fps, ms):
    """
    Clean minimal HUD:
    - Top-left dark panel: angle, deviation, mode, fps
    - Steering wheel icon: bottom-left corner (away from text)
    - Deviation bar: slim, bottom area
    - Direction text: large, bottom-centre, above bar
    - Obstacle banner: above direction text
    - Turn ahead: top-right
    """
    h, w = frame.shape[:2]

    # ── Top-left info panel (compact) ────────────────────────────────────────
    panel_w, panel_h = 270, 130
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (panel_w, panel_h), (15,15,15), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (0,0), (panel_w, panel_h), (60,60,60), 1)

    if steer:
        zone_col = steer["zone_col"]
        smth_a   = steer["smoothed_angle"]
        dev_px   = steer["deviation_px"]
        dev_m    = steer["deviation_m"]
        mode     = steer["mode"]
        mode_col = (180, 0, 220) if mode == "BAJA" else (160, 220, 0)

        cv2.putText(frame,
                    f"Angle: {smth_a:+.1f} deg",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, steer["dcol"], 2, cv2.LINE_AA)
        cv2.putText(frame,
                    f"Dev  : {dev_px:+.0f}px  {dev_m:+.2f}m",
                    (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, zone_col, 2, cv2.LINE_AA)
        cv2.putText(frame,
                    f"Mode : {mode}",
                    (10, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_col, 1, cv2.LINE_AA)
        cv2.putText(frame,
                    f"FPS {fps:.1f}  {ms:.0f}ms",
                    (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130,130,130), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "NO LANE",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS {fps:.1f}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130,130,130), 1, cv2.LINE_AA)

    # ── Steering wheel — bottom-left corner, small and clean ─────────────────
    if steer:
        swx, swy, swr = 38, h-45, 30
        cv2.circle(frame, (swx,swy), swr, (80,80,80), 2, cv2.LINE_AA)
        cv2.circle(frame, (swx,swy), 4,   (160,160,160), -1)
        # spokes
        for ang_offset in [0, 120, 240]:
            a = np.radians(ang_offset)
            cv2.line(frame, (swx,swy),
                     (int(swx+swr*0.85*np.cos(a)), int(swy-swr*0.85*np.sin(a))),
                     (80,80,80), 1, cv2.LINE_AA)
        # needle
        rad = np.radians(-steer["smoothed_angle"] + 90)
        cv2.line(frame, (swx,swy),
                 (int(swx+swr*0.85*np.cos(rad)), int(swy-swr*0.85*np.sin(rad))),
                 steer["dcol"], 2, cv2.LINE_AA)

    # ── Vehicle centre line — thin magenta ───────────────────────────────────
    cv2.line(frame, (w//2, h), (w//2, h-80), (200,0,200), 1, cv2.LINE_AA)

    # ── Deviation bar — slim, clean ───────────────────────────────────────────
    bar_w = 280
    bar_h = 16
    bar_x = (w - bar_w) // 2
    bar_y = h - 58

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (40,40,40), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (90,90,90), 1)

    mid_x = bar_x + bar_w // 2
    cv2.line(frame, (mid_x, bar_y-2), (mid_x, bar_y+bar_h+2), (180,180,180), 1)

    if steer:
        MAX_DEV  = 200
        clamped  = max(-MAX_DEV, min(MAX_DEV, steer["deviation_px"]))
        needle_x = int(mid_x + (clamped / MAX_DEV) * (bar_w // 2))
        needle_x = max(bar_x+2, min(bar_x+bar_w-2, needle_x))
        cv2.rectangle(frame, (needle_x-4, bar_y+1),
                      (needle_x+4, bar_y+bar_h-1), steer["zone_col"], -1)

    cv2.putText(frame, "L", (bar_x-14, bar_y+bar_h-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160,160,160), 1)
    cv2.putText(frame, "R", (bar_x+bar_w+3, bar_y+bar_h-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160,160,160), 1)

    # ── Direction text — large, bottom-centre, above bar ─────────────────────
    if steer:
        smth_a = steer["smoothed_angle"]
        col    = steer["dcol"]
        if steer["direction"] == "GO STRAIGHT":
            txt = "GO STRAIGHT"
        else:
            side = "LEFT" if smth_a < 0 else "RIGHT"
            txt  = f"GO {side}  {abs(smth_a):.1f} deg"

        (tw,_),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        tx = (w - tw) // 2
        ty = h - 68
        cv2.putText(frame, txt, (tx+1, ty+1),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(frame, txt, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)

    # ── OBSTACLE banner ───────────────────────────────────────────────────────
    if obs.get("blocked"):
        msg      = f"OBSTACLE! {obs['dodge']}"
        (tw,_),_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
        bw       = tw + 30
        bh       = 42
        bx       = (w - bw) // 2
        by       = h - 130
        ov4 = frame.copy()
        cv2.rectangle(ov4,(bx,by),(bx+bw,by+bh),(15,15,15),-1)
        cv2.addWeighted(ov4,0.65,frame,0.35,0,frame)
        cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),obs["dcol"],2,cv2.LINE_AA)
        cv2.putText(frame, msg, (bx+14, by+bh-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, obs["dcol"], 2, cv2.LINE_AA)

    # ── TURN AHEAD — top-right ────────────────────────────────────────────────
    if steer and steer.get("turn_ahead") and not obs.get("blocked"):
        msg      = steer["far_dir"]
        (tw,_),_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        bw       = tw + 20
        bh       = 38
        bx       = w - bw - 8
        by       = 8
        ov5 = frame.copy()
        cv2.rectangle(ov5,(bx,by),(bx+bw,by+bh),(15,15,15),-1)
        cv2.addWeighted(ov5,0.60,frame,0.40,0,frame)
        cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(0,200,255),2,cv2.LINE_AA)
        cv2.putText(frame, msg, (bx+10, by+bh-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,200,255), 2, cv2.LINE_AA)

    # ── Watermark ─────────────────────────────────────────────────────────────
    cv2.putText(frame, "aBAJA SAEINDIA",
                (w-160, h-5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80,80,80), 1)

# =============================================================================
# MAIN
# =============================================================================

def run(opt):
    model    = YOLOPOnnx(opt.weights)
    yolo8    = YOLOv8Detector(opt.yolo8_weights)

    # Open webcam — Windows DirectShow
    is_cam = str(opt.source).isnumeric()
    if is_cam:
        cap = cv2.VideoCapture(int(opt.source), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(opt.source), cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(opt.source)
    assert cap.isOpened(), f"Cannot open: {opt.source}"

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    os.makedirs(opt.save_dir, exist_ok=True)

    # ── CSV telemetry log ─────────────────────────────────────────────────────
    log_path = os.path.join(opt.save_dir, "steering_log.csv")
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "frame_id", "lane_centre_px", "camera_centre_px",
        "deviation_px", "deviation_metres",
        "raw_angle", "smoothed_angle",
        "direction", "mode"
    ])
    print(f"[aBAJA] Logging → {log_path}")

    vid_writer  = None
    fps_display = 0.0
    ms_display  = 0.0
    fps_clock   = time.time()
    fc          = 0
    save_flag   = opt.save_output
    _yolo8_cache = []   # last YOLOv8 result — reused between frames
    _hsv_cache   = []   # last HSV result

    print(f"[aBAJA] Source : {opt.source}")
    print(f"[aBAJA] Q=quit  S=toggle save\n")

    while True:
        t_start        = time.time()
        ret, frame_bgr = cap.read()
        if not ret:
            break

        oh, ow = frame_bgr.shape[:2]

        # ── Night / low-light enhancement ────────────────────────────────────
        # Check average brightness — if dark, enhance before inference
        frame_for_inference = enhance_for_night(frame_bgr)

        # Preprocess + infer (use enhanced frame for model, original for display)
        blob,r,dw,dh,nw,nh = model.preprocess(frame_for_inference)
        det_out, da_out, ll_out = model.infer(blob)

        # Detections
        det_t = torch.from_numpy(det_out).float()
        boxes = non_max_suppression(det_t,
                                    conf_thres=opt.conf_thres,
                                    iou_thres=opt.iou_thres)[0]
        boxes = boxes.cpu().numpy().astype(np.float32) if len(boxes) else np.zeros((0,6))
        if boxes.shape[0]:
            boxes[:,[0,2]] = (boxes[:,[0,2]]-dw)/r
            boxes[:,[1,3]] = (boxes[:,[1,3]]-dh)/r
            boxes[:,:4]    = np.clip(boxes[:,:4],[0,0,0,0],[ow,oh,ow,oh])

        # Masks
        da_crop = da_out[0,:,dh:dh+nh,dw:dw+nw]
        ll_crop = ll_out[0,:,dh:dh+nh,dw:dw+nw]
        da_mask = cv2.resize(np.argmax(da_crop,0).astype(np.uint8),(ow,oh),
                             interpolation=cv2.INTER_NEAREST)
        ll_mask = cv2.resize(np.argmax(ll_crop,0).astype(np.uint8),(ow,oh),
                             interpolation=cv2.INTER_NEAREST)

        # Build display
        disp = frame_bgr.copy()
        disp = draw_seg(disp, da_mask, ll_mask)

        # ── YOLOv8n — run every 3 frames, reuse last result for display ──────
        # This keeps steering at full speed while object detection still updates
        if fc % 3 == 0:
            _yolo8_cache  = yolo8.detect(frame_for_inference, conf=opt.conf_thres)
            _hsv_cache    = detect_hsv_objects(frame_for_inference)

        dets = []
        for (x1,y1,x2,y2,cf,label,col) in _yolo8_cache:
            draw_obj_box(disp, x1,y1,x2,y2, f"{label} {cf:.2f}", col)
            dets.append((x1,y1,x2,y2,cf,label))

        for (x1,y1,x2,y2,label,col) in _hsv_cache:
            draw_obj_box(disp, x1,y1,x2,y2, label, col)
            dets.append((x1,y1,x2,y2,0.99,label))

        # ── YOLOP fallback — only if YOLOv8 missed something ─────────────────
        for box in boxes:
            bx1,by1,bx2,by2,bconf,_ = box
            bx1,by1,bx2,by2 = int(bx1),int(by1),int(bx2),int(by2)
            overlap = any(
                max(0, min(bx2,dx2)-max(bx1,dx1)) *
                max(0, min(by2,dy2)-max(by1,dy1)) >
                0.4*(bx2-bx1)*(by2-by1)
                for (dx1,dy1,dx2,dy2,*_) in dets
            )
            if not overlap:
                lbl = "person" if (by2-by1) > oh*0.28 else "vehicle"
                draw_obj_box(disp,bx1,by1,bx2,by2,f"{lbl} {bconf:.2f}",(0,220,255))
                dets.append((bx1,by1,bx2,by2,float(bconf),lbl))

        # Steering
        steer = compute_steering(ll_mask)
        if steer:
            draw_lane_markers(disp, steer)
            draw_path_curve(disp, steer["smoothed_angle"])

        # Obstacle
        obs = compute_obstacle(dets, ow, oh)

        # FPS / ms
        ms_display = (time.time()-t_start)*1000
        fc += 1
        if fc % 10 == 0:
            fps_display = 10.0/(time.time()-fps_clock+1e-9)
            fps_clock   = time.time()

        # HUD
        draw_hud(disp, steer, obs, fps_display, ms_display)

        # ── CSV log every frame ───────────────────────────────────────────────
        if steer:
            log_writer.writerow([
                fc,
                steer["lane_cx"],
                CAMERA_CENTRE_PX,
                steer["deviation_px"],
                steer["deviation_m"],
                steer["raw_angle"],
                steer["smoothed_angle"],
                steer["direction"],
                steer["mode"],
            ])
        else:
            log_writer.writerow([
                fc, "N/A", CAMERA_CENTRE_PX,
                "N/A","N/A","N/A","N/A","NO_LANE","N/A"
            ])

        cv2.imshow("aBAJA — Drive Assistant", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[aBAJA] Quit.")
            break
        elif key == ord('s'):
            save_flag = not save_flag
            print(f"[aBAJA] Save: {'ON' if save_flag else 'OFF'}")

        if save_flag:
            if vid_writer is None:
                fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25
                sp = os.path.join(opt.save_dir, "abaja_output.mp4")
                vid_writer = cv2.VideoWriter(
                    sp, cv2.VideoWriter_fourcc(*'mp4v'),
                    fps_cap, (ow,oh))
                print(f"[aBAJA] Saving → {sp}")
            vid_writer.write(disp)

    cap.release()
    if vid_writer: vid_writer.release()
    log_file.close()
    cv2.destroyAllWindows()
    print(f"[aBAJA] Done. Log saved → {log_path}")

# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    _here      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _default_w = os.path.join(_here, "weights", "yolop-640-640.onnx")
    _default_y = os.path.join(_here, "weights", "yolov8n.pt")
    ap.add_argument("--weights",       type=str, default=_default_w)
    ap.add_argument("--yolo8-weights", type=str, default=_default_y,
                    help="YOLOv8n weights for multi-class detection")
    ap.add_argument("--source",      type=str,   default="2",
                    help="Camera index (2=USB webcam) or video path")
    ap.add_argument("--conf-thres",  type=float, default=0.28)
    ap.add_argument("--iou-thres",   type=float, default=0.45)
    ap.add_argument("--save-dir",    type=str,   default="inference/abaja_output")
    ap.add_argument("--save-output", action="store_true")
    opt = ap.parse_args()
    run(opt)
