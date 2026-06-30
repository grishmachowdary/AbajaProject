# =============================================================================
# aBAJA SAEINDIA — COMPLETE AUTONOMOUS PIPELINE
#
# Full flow:
#   YOLOP (ONNX)
#     → Camera Calibration (intrinsic matrix)
#     → BEV Transform (perspective → top-down)
#     → Lane Centre Extraction (polynomial fit in BEV)
#     → Pure Pursuit Controller (vehicle wheelbase geometry)
#     → Steering Command (angle + direction)
#     → Display / CAN-ready output
#
# Vehicle specs (aBAJA SAE vehicle):
#   Wheelbase         : 1270 mm  = 1.270 m
#   Track width       : 1193.8 mm = 1.194 m
#   Vehicle width     : 1371.6 mm = 1.372 m
#   Tire OD           : 23 in = 0.584 m  → radius 0.292 m
#   Gear ratio        : 10:1
#   Max speed         : 30 km/h
#
# Run:
#   python AbajaProject/tools/abaja_drive.py --source 2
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

# CAN/Serial output — optional, only used if --can-port is specified
try:
    import serial as _serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from lib.core.general import non_max_suppression

# =============================================================================
# VEHICLE CONSTANTS  (from aBAJA spec sheet)
# =============================================================================

WHEELBASE_M         = 1.270    # L  — used in Pure Pursuit formula
TRACK_WIDTH_M       = 1.194    # front/rear track width
VEHICLE_WIDTH_M     = 1.372
TIRE_RADIUS_M       = 0.292    # OD 23in / 2
GEAR_RATIO          = 10.0
MAX_SPEED_KMH       = 30.0
MAX_STEER_DEG       = 60.0     # 80% of 75deg manual (rulebook)

# =============================================================================
# CAMERA CALIBRATION — Logitech C270
# =============================================================================
# Specs: 640x480, Horizontal FOV = 60 degrees
# FOCAL_LENGTH = (IMG_W/2) / tan(FOV_H/2)
#              = 320 / tan(30°)
#              = 320 / 0.57735
#              = 554.3 px
#
# CAM_HEIGHT_M: measure from ground to camera lens on your vehicle mount.
# Default 0.90m — adjust if your mount is different.

IMG_W = 640
IMG_H = 480

FOCAL_LENGTH    = 554.3    # px — computed from Logitech C270 FOV 60deg
CAM_CX          = IMG_W / 2.0   # 320
CAM_CY          = IMG_H / 2.0   # 240
CAM_HEIGHT_M    = 1.524    # metres — measured: 60 inches = 1524mm (vehicle roof height)
CAM_PITCH_DEG   = 15.0     # tilt downward — TUNE per mount angle

# =============================================================================
# BEV TRANSFORM
# =============================================================================
# BEV_SRC points are auto-computed from the drivable area mask each frame.
# This removes the need for manual calibration on any track.
# Fallback static points used only when no drivable area is detected.

BEV_W = 400
BEV_H = 400

# Fallback static trapezoid (used only if drivable area mask unavailable)
BEV_SRC_DEFAULT = np.float32([
    [int(IMG_W * 0.10), int(IMG_H * 0.98)],
    [int(IMG_W * 0.90), int(IMG_H * 0.98)],
    [int(IMG_W * 0.58), int(IMG_H * 0.72)],
    [int(IMG_W * 0.42), int(IMG_H * 0.72)],
])

BEV_DST = np.float32([
    [int(BEV_W * 0.20), BEV_H - 10],
    [int(BEV_W * 0.80), BEV_H - 10],
    [int(BEV_W * 0.80), 10],
    [int(BEV_W * 0.20), 10],
])

BEV_M_PER_PX = 0.015

# Will be updated each frame from drivable area
_bev_src_current = BEV_SRC_DEFAULT.copy()
_M_BEV           = cv2.getPerspectiveTransform(BEV_SRC_DEFAULT, BEV_DST)
_M_BEV_INV       = cv2.getPerspectiveTransform(BEV_DST, BEV_SRC_DEFAULT)


def update_bev_from_da(da_mask, ll_mask=None):
    """
    Auto-compute BEV trapezoid.
    Priority:
      1. Use lane lines if both left AND right are visible — most accurate
      2. Fall back to drivable area boundary — less accurate but robust
    """
    global _bev_src_current, _M_BEV, _M_BEV_INV

    h, w = da_mask.shape

    # ── Try lane-line based trapezoid first ───────────────────────────────────
    if ll_mask is not None and np.count_nonzero(ll_mask) > 500:
        slices = [int(h*0.92), int(h*0.80), int(h*0.68)]
        ll_pts = []
        valid  = True
        for y in slices:
            row  = ll_mask[y, :]
            cols = np.where(row > 0)[0]
            if len(cols) < 10:
                valid = False
                break
            # Lane lines appear as two clusters (left and right)
            # Use outermost pixels as boundaries
            lx = int(np.percentile(cols, 10))
            rx = int(np.percentile(cols, 90))
            if rx - lx < 30:
                valid = False
                break
            ll_pts.append((lx, y, rx, y))

        if valid and len(ll_pts) == 3:
            bl = [ll_pts[0][0], ll_pts[0][1]]
            br = [ll_pts[0][2], ll_pts[0][3]]
            tr = [ll_pts[2][2], ll_pts[2][3]]
            tl = [ll_pts[2][0], ll_pts[2][1]]
            bottom_w = br[0] - bl[0]
            top_w    = tr[0] - tl[0]
            if bottom_w > 40 and top_w > 10 and bottom_w > top_w:
                src = np.float32([bl, br, tr, tl])
                _bev_src_current = src
                _M_BEV     = cv2.getPerspectiveTransform(src, BEV_DST)
                _M_BEV_INV = cv2.getPerspectiveTransform(BEV_DST, src)
                return   # lane-based trapezoid — most accurate

    # ── Fall back to drivable area boundary ───────────────────────────────────
    slices = [int(h*0.92), int(h*0.80), int(h*0.68)]
    pts    = []
    valid  = True
    for y in slices:
        row  = da_mask[y, :]
        cols = np.where(row > 0)[0]
        if len(cols) < 20:
            valid = False
            break
        lx = int(np.percentile(cols, 5))
        rx = int(np.percentile(cols, 95))
        pts.append((lx, y, rx, y))

    if not valid or len(pts) < 3:
        return

    bl = [pts[0][0], pts[0][1]]
    br = [pts[0][2], pts[0][3]]
    tr = [pts[2][2], pts[2][3]]
    tl = [pts[2][0], pts[2][1]]
    bottom_w = br[0] - bl[0]
    top_w    = tr[0] - tl[0]
    if bottom_w < 30 or top_w < 10 or bottom_w < top_w:
        return

    src = np.float32([bl, br, tr, tl])
    _bev_src_current = src
    _M_BEV     = cv2.getPerspectiveTransform(src, BEV_DST)
    _M_BEV_INV = cv2.getPerspectiveTransform(BEV_DST, src)

# =============================================================================
# PURE PURSUIT CONSTANTS
# =============================================================================
# Lookahead distance scales with speed: ld = k * v
# At 30 km/h = 8.33 m/s, k=0.5 → ld = 4.17 m
# At low speed (testing), ld minimum = 1.5 m
PURE_PURSUIT_K      = 0.5    # lookahead gain (tune per track)
LOOKAHEAD_MIN_M     = 1.5    # minimum lookahead distance
LOOKAHEAD_MAX_M     = 6.0    # maximum lookahead distance

# =============================================================================
# STABILITY / SMOOTHING
# =============================================================================
SMOOTH_N            = 5
LANE_CX_HISTORY     = 7
MAX_DEG_PER_FRAME   = 5.0     # rate limiter — max angle change per frame
STRAIGHT_DEG        = 4.0     # dead-band

# =============================================================================
# DETECTION
# =============================================================================
ONNX_SIZE   = 640
MEAN        = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD         = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CENTRE_ZONE = 0.30
OBS_Y_FRAC  = 0.38

YOLO8_CLASSES = {
    0:  ("person",        (0,  140, 255)),
    1:  ("bicycle",       (0,  255, 200)),
    2:  ("car",           (0,   0,  220)),
    3:  ("motorcycle",    (0,   60, 255)),
    5:  ("bus",           (0,   0,  180)),
    7:  ("truck",         (0,   0,  160)),
    9:  ("traffic light", (0,  255, 255)),
    19: ("cow",           (100, 60, 200)),
}

NIGHT_THRESH = 120

ZONE_COLOURS = [
    (20,   (0,   200,   0)),
    (60,   (0,   210, 255)),
    (120,  (0,   140, 255)),
    (200,  (0,     0, 255)),
    (9999, (200,   0, 200)),
]

def zone_colour(dev_px):
    for t, c in ZONE_COLOURS:
        if abs(dev_px) <= t:
            return c
    return ZONE_COLOURS[-1][1]

def zone_mode(dev_px):
    return "BAJA" if abs(dev_px) > 200 else "LANE_KEEP"

# =============================================================================
# YOLOP ONNX MODEL
# =============================================================================

class YOLOPOnnx:
    def __init__(self, path):
        ort.set_default_logger_severity(4)
        self.sess  = ort.InferenceSession(path)
        self.iname = self.sess.get_inputs()[0].name
        print(f"[aBAJA] YOLOP: {path}")

    def preprocess(self, bgr):
        h0, w0 = bgr.shape[:2]
        r      = min(ONNX_SIZE / h0, ONNX_SIZE / w0)
        nw, nh = int(round(w0*r)), int(round(h0*r))
        canvas = np.full((ONNX_SIZE, ONNX_SIZE, 3), 114, np.uint8)
        dw, dh = (ONNX_SIZE-nw)//2, (ONNX_SIZE-nh)//2
        canvas[dh:dh+nh, dw:dw+nw] = cv2.resize(bgr, (nw,nh), interpolation=cv2.INTER_AREA)
        rgb  = canvas[:,:,::-1].astype(np.float32)/255.0
        blob = ((rgb-MEAN)/STD).transpose(2,0,1)[np.newaxis].astype(np.float32)
        return blob, r, dw, dh, nw, nh

    def infer(self, blob):
        return self.sess.run(
            ['det_out','drive_area_seg','lane_line_seg'],
            {self.iname: blob})


# =============================================================================
# YOLOV8n MULTI-CLASS DETECTOR
# =============================================================================

class YOLOv8Detector:
    def __init__(self, path):
        self.model = YOLO(path)
        self.model.fuse()
        print(f"[aBAJA] YOLOv8n: {path}")

    def detect(self, frame, conf=0.28):
        """
        Improved detection:
        - Lower conf=0.28 catches more distant/partial objects
        - Merge overlapping boxes of same class (NMS already done by YOLO)
        - Filter boxes that are too small to be real threats (noise)
        """
        results = self.model(frame, verbose=False, conf=conf, iou=0.40)[0]
        dets = []
        h, w = frame.shape[:2]
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in YOLO8_CLASSES:
                continue
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cf = float(box.conf[0])
            # Filter tiny boxes — must be at least 1.5% of frame area
            box_area = (x2-x1)*(y2-y1)
            if box_area < (h*w*0.015):
                continue
            label, col = YOLO8_CLASSES[cls_id]
            dets.append((x1,y1,x2,y2,cf,label,col))
        return dets


# =============================================================================
# HSV DETECTOR — cones, barricades, traffic lights
# =============================================================================

def detect_hsv(frame):
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = frame.shape[:2]
    dets = []

    # Orange cones
    cm = cv2.inRange(hsv, np.array([5,150,100]), np.array([20,255,255]))
    cm = cv2.morphologyEx(cm, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    for c in cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 300: continue
        x,y,bw,bh = cv2.boundingRect(c)
        if bh >= bw*0.8:
            dets.append((x,y,x+bw,y+bh,"cone",(0,140,255)))

    # Yellow barricades
    bm = cv2.inRange(hsv, np.array([20,120,100]), np.array([35,255,255]))
    bm = cv2.morphologyEx(bm, cv2.MORPH_OPEN, np.ones((7,7),np.uint8))
    for c in cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 1500: continue
        x,y,bw,bh = cv2.boundingRect(c)
        if bw >= bh*1.5:
            dets.append((x,y,x+bw,y+bh,"barricade",(180,0,255)))

    # Traffic lights
    r1 = cv2.inRange(hsv, np.array([0,150,100]),   np.array([10,255,255]))
    r2 = cv2.inRange(hsv, np.array([170,150,100]), np.array([180,255,255]))
    rm = cv2.bitwise_or(r1,r2)
    gm = cv2.inRange(hsv, np.array([50,150,100]),  np.array([80,255,255]))
    am = cv2.inRange(hsv, np.array([15,150,100]),  np.array([28,255,255]))
    for mask,lbl,col in [(rm,"TL:RED",(0,0,255)),(gm,"TL:GREEN",(0,200,0)),(am,"TL:AMBER",(0,165,255))]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < 200: continue
            x,y,bw,bh = cv2.boundingRect(c)
            if bw < bh and bw < w*0.15:
                dets.append((x,y,x+bw,y+bh,lbl,col))
    return dets


# =============================================================================
# NIGHT ENHANCEMENT
# =============================================================================

def enhance_night(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    br  = float(np.mean(hsv[:,:,2]))
    if br >= NIGHT_THRESH:
        return frame
    gamma = max(0.30, min(0.70, br/150.0))
    lut   = np.array([min(255,int((i/255.0)**(1/gamma)*255)) for i in range(256)], dtype=np.uint8)
    bright = cv2.LUT(frame, lut)
    lab    = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l,a,b  = cv2.split(lab)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    lab    = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# =============================================================================
# BEV LANE CENTRE EXTRACTION
# =============================================================================

def extract_lane_centre_bev(ll_mask_orig, da_mask_orig=None):
    """
    Step 1: Warp lane mask to Bird's Eye View
    Step 2: Find left/right lane pixels in BEV
    Step 3: Fit polynomials, compute lane centre in BEV
    Step 4: Convert BEV centre pixel to real-world lateral offset (metres)

    Returns dict or None.
    """
    # Dilate lane mask before warping — thin lines disappear in perspective warp
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    ll_thick = cv2.dilate(ll_mask_orig, kernel, iterations=3)

    # Warp lane mask to BEV
    ll_bev = cv2.warpPerspective(ll_thick, _M_BEV, (BEV_W, BEV_H))

    # Use bottom 60% of BEV (closest road area)
    roi_y0  = int(BEV_H * 0.40)
    roi     = ll_bev[roi_y0:]
    ys, xs  = np.where(roi > 0)

    # If lane mask too sparse in BEV, use drivable area centre as fallback
    if len(xs) < 40 and da_mask_orig is not None:
        # Warp drivable area to BEV — much denser, gives road centre
        da_bev    = cv2.warpPerspective(da_mask_orig, _M_BEV, (BEV_W, BEV_H))
        da_roi    = da_bev[roi_y0:]
        da_ys, da_xs = np.where(da_roi > 0)
        if len(da_xs) >= 40:
            # Lane centre = horizontal centre of drivable area in BEV
            xs, ys = da_xs, da_ys
            # Rebuild ll_bev from da for display
            ll_bev[roi_y0:][da_roi > 0] = 128   # mark as fallback pixels
        else:
            return None
    elif len(xs) < 40:
        return None

    # Split left/right by histogram valley
    lx, ly, rx, ry = _bev_split(xs, ys)

    lfit = np.polyfit(ly, lx, 2) if len(lx) >= 30 else None
    rfit = np.polyfit(ry, rx, 2) if len(rx) >= 30 else None

    yb = roi.shape[0] - 1

    # ── Vehicle centre in BEV and dynamic scale ───────────────────────────────
    # The vehicle centre in BEV is NOT always BEV_W//2.
    # It's the projection of camera centre (IMG_W//2) through the warp.
    # Compute by warping the bottom-centre of the source trapezoid.
    src_bottom_centre = np.float32([[[IMG_W / 2.0, _bev_src_current[0][1]]]])
    bev_centre_pt     = cv2.perspectiveTransform(src_bottom_centre, _M_BEV)
    bev_cx_px         = float(bev_centre_pt[0][0][0])

    # Dynamic m/px: use the actual road width in BEV from the trapezoid.
    # Bottom of trapezoid in BEV = BEV_DST[0] and BEV_DST[1]
    bev_road_width_px = float(BEV_DST[1][0] - BEV_DST[0][0])   # ~240px
    # Real road width from trapezoid source points
    src_road_width_px = float(_bev_src_current[1][0] - _bev_src_current[0][0])
    # Convert to metres using camera geometry:
    # Correct distance = height / tan(pitch + half_VFOV)
    # This accounts for the camera tilting down AND the image bottom being
    # further below the optical axis than pitch alone suggests
    import math as _math
    VFOV_half    = _math.degrees(_math.atan(IMG_H / (2.0 * FOCAL_LENGTH)))
    angle_bottom = CAM_PITCH_DEG + VFOV_half   # total angle to bottom of frame
    dist_to_bottom_m = CAM_HEIGHT_M / _math.tan(_math.radians(angle_bottom))
    dist_to_bottom_m = float(np.clip(dist_to_bottom_m, 0.5, 8.0))
    real_road_width_m = (src_road_width_px / FOCAL_LENGTH) * dist_to_bottom_m
    real_road_width_m = float(np.clip(real_road_width_m, 1.5, 8.0))
    m_per_px_dynamic  = real_road_width_m / max(bev_road_width_px, 1)

    if lfit is not None and rfit is not None:
        lane_cx_bev = float((np.polyval(lfit,yb) + np.polyval(rfit,yb)) / 2)
        # When both lanes visible, also compute lane width for better scale
        left_x  = np.polyval(lfit, yb)
        right_x = np.polyval(rfit, yb)
        lane_width_bev_px = abs(right_x - left_x)
        # Standard lane width ~3.5m — use this for more accurate scale
        if lane_width_bev_px > 20:
            m_per_px_dynamic = 3.5 / lane_width_bev_px
    elif lfit is not None:
        lane_cx_bev = float(np.polyval(lfit,yb) + BEV_W*0.18)
    elif rfit is not None:
        lane_cx_bev = float(np.polyval(rfit,yb) - BEV_W*0.18)
    else:
        return None

    # Lateral offset using dynamic scale
    # Clamp tighter — physically a lane is max 3.5m wide so max drift is ~1.75m
    lateral_offset_m = float(np.clip(
        (lane_cx_bev - bev_cx_px) * m_per_px_dynamic,
        -1.75, 1.75))

    # Lookahead point — 2m ahead in BEV pixels
    lookahead_px = int(2.0 / max(m_per_px_dynamic, 0.001))
    lookahead_px = int(np.clip(lookahead_px, 10, roi.shape[0]-1))
    y_look       = max(0, yb - lookahead_px)

    if lfit is not None and rfit is not None:
        cx_look = float((np.polyval(lfit, y_look) + np.polyval(rfit, y_look)) / 2)
    else:
        cx_look = lane_cx_bev

    look_offset_m = float(np.clip(
        (cx_look - bev_cx_px) * m_per_px_dynamic,
        -2.0, 2.0))

    # BEV debug image — show both drivable area and lane lines
    bev_display = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
    # Drivable area in green
    if da_mask_orig is not None:
        da_thick = cv2.dilate(da_mask_orig, np.ones((5,5),np.uint8), iterations=1)
        da_bev   = cv2.warpPerspective(da_thick, _M_BEV, (BEV_W, BEV_H))
        bev_display[da_bev > 0] = [0, 80, 0]
    # Lane lines in bright blue
    bev_display[ll_bev > 0] = [255, 100, 0]
    # Dots and lines
    cv2.circle(bev_display, (int(lane_cx_bev), roi_y0+yb),     6, (0,255,0),   -1)
    cv2.circle(bev_display, (int(cx_look),     roi_y0+y_look), 6, (0,100,255), -1)
    cv2.line(bev_display, (int(bev_cx_px),0),(int(bev_cx_px),BEV_H),(255,0,255),1)
    cv2.putText(bev_display, f"{m_per_px_dynamic*1000:.1f}mm/px",
                (4, BEV_H-6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)

    return {
        "lateral_offset_m": round(lateral_offset_m, 3),
        "look_offset_m":    round(look_offset_m, 3),
        "lane_cx_bev":      int(lane_cx_bev),
        "lfit":             lfit,
        "rfit":             rfit,
        "roi_y0":           roi_y0,
        "bev_display":      bev_display,
        "m_per_px":         round(m_per_px_dynamic, 5),
    }


def _bev_split(xs, ys):
    if len(xs) < 20:
        return np.array([]),np.array([]),np.array([]),np.array([])
    bins        = max((int(xs.max())-int(xs.min()))//4, 10)
    hist, edges = np.histogram(xs, bins=bins)
    sm          = np.convolve(hist, np.ones(3)/3, mode='same')
    peaks       = sorted([(sm[i],i) for i in range(1,len(sm)-1)
                          if sm[i]>=sm[i-1] and sm[i]>=sm[i+1]], reverse=True)
    if len(peaks)>=2:
        p1,p2   = sorted([peaks[0][1],peaks[1][1]])
        valley  = p1+int(np.argmin(sm[p1:p2+1]))
        split_x = int(edges[valley])
    else:
        split_x = int((xs.min()+xs.max())/2)
    ml,mr = xs<split_x, xs>=split_x
    return xs[ml],ys[ml],xs[mr],ys[mr]


# =============================================================================
# PURE PURSUIT CONTROLLER
# =============================================================================
# Formula:
#   delta = arctan( 2 * L * sin(alpha) / ld )
#
# Where:
#   L     = wheelbase (1.270 m)
#   ld    = lookahead distance (speed-dependent)
#   alpha = angle from vehicle heading to lookahead point
#         = arctan(look_offset_m / ld)
#   delta = required front wheel steering angle

_pp_buf      = deque(maxlen=SMOOTH_N)
_pp_prev     = 0.0
_cx_hist     = deque(maxlen=LANE_CX_HISTORY)
_offset_hist = deque(maxlen=7)
_dir_buf     = deque(maxlen=3)    # direction confirmation buffer — 3 frames agree

def pure_pursuit(bev_result, speed_kmh=5.0):
    """
    Computes steering angle using Pure Pursuit algorithm.

    speed_kmh: current vehicle speed. Use 5.0 for slow test, 30.0 for max.
    Returns dict with steering angle, direction, all debug values.
    """
    global _pp_prev

    lateral_m = bev_result["lateral_offset_m"]
    look_m    = bev_result["look_offset_m"]

    # Median filter on lateral offset — kills single-frame spikes
    # from bad drivable area detection (crowds, buildings bleeding into mask)
    _offset_hist.append(lateral_m)
    lateral_m = float(np.median(list(_offset_hist)))

    # Additional sanity: if steer angle is near zero but offset is large,
    # the offset is likely wrong (BEV calibration off) — trust the angle more
    look_m = float(np.clip(look_m, -1.75, 1.75))

    # Speed-adaptive lookahead distance
    speed_ms = speed_kmh / 3.6
    ld       = float(np.clip(PURE_PURSUIT_K * speed_ms,
                              LOOKAHEAD_MIN_M, LOOKAHEAD_MAX_M))

    # Alpha: angle from vehicle axis to lookahead point
    # look_m is lateral offset at lookahead distance ld
    alpha = np.arctan2(look_m, ld)   # radians

    # Pure Pursuit steering angle (front wheel angle)
    # delta = arctan(2 * L * sin(alpha) / ld)
    delta_rad = np.arctan2(2.0 * WHEELBASE_M * np.sin(alpha), ld)
    delta_deg = float(np.degrees(delta_rad))

    # Cap to rulebook max
    delta_deg = float(np.clip(delta_deg, -MAX_STEER_DEG, MAX_STEER_DEG))

    # Smooth
    _pp_buf.append(delta_deg)
    smoothed = sum(_pp_buf) / len(_pp_buf)

    # Rate limit
    delta_frame = smoothed - _pp_prev
    if abs(delta_frame) > MAX_DEG_PER_FRAME:
        smoothed = _pp_prev + np.sign(delta_frame) * MAX_DEG_PER_FRAME
    smoothed = float(np.clip(smoothed, -MAX_STEER_DEG, MAX_STEER_DEG))
    _pp_prev  = smoothed

    # Direction
    if smoothed > STRAIGHT_DEG:
        direction, dcol = "GO RIGHT",    (0, 60, 255)
    elif smoothed < -STRAIGHT_DEG:
        direction, dcol = "GO LEFT",     (255, 60, 0)
    else:
        direction, dcol = "GO STRAIGHT", (0, 210, 0)

    # Direction confirmation — only change direction if 3 consecutive frames agree
    # This prevents single-frame flips between LEFT and RIGHT
    _dir_buf.append(direction)
    if len(_dir_buf) == 3 and len(set(_dir_buf)) == 1:
        confirmed_direction = direction
    elif len(_dir_buf) > 0:
        confirmed_direction = _dir_buf[0]   # hold last confirmed
    else:
        confirmed_direction = direction

    if confirmed_direction != direction:
        direction = confirmed_direction
        if direction == "GO RIGHT":
            dcol = (0, 60, 255)
        elif direction == "GO LEFT":
            dcol = (255, 60, 0)
        else:
            dcol = (0, 210, 0)

    # Deviation in pixels for zone colour (approx from lateral offset)
    dev_px  = int(lateral_m / BEV_M_PER_PX)
    dev_px  = int(np.clip(dev_px, -400, 400))
    zcol    = zone_colour(dev_px)
    mode    = zone_mode(dev_px)

    return {
        "delta_deg":    round(smoothed, 2),
        "raw_deg":      round(delta_deg, 2),
        "alpha_deg":    round(np.degrees(alpha), 2),
        "ld_m":         round(ld, 2),
        "lateral_m":    lateral_m,
        "look_m":       look_m,
        "direction":    direction,
        "dcol":         dcol,
        "dev_px":       dev_px,
        "zone_col":     zcol,
        "mode":         mode,
    }


# =============================================================================
# OBSTACLE AVOIDANCE
# =============================================================================

def compute_obstacle(dets, fw, fh):
    zl = int(fw*(0.5-CENTRE_ZONE/2))
    zr = int(fw*(0.5+CENTRE_ZONE/2))
    my = int(fh*OBS_Y_FRAC)
    threats = [d for d in dets
               if (d[1]+d[3])//2 >= my
               and zl <= (d[0]+d[2])//2 <= zr]
    if not threats:
        return {"blocked": False}
    t  = max(threats, key=lambda d:(d[2]-d[0])*(d[3]-d[1]))
    cx = (t[0]+t[2])//2
    if (fw-cx) >= cx:
        return {"blocked":True,"dodge":"DODGE RIGHT","dcol":(0,60,255)}
    return {"blocked":True,"dodge":"DODGE LEFT","dcol":(255,60,0)}

# =============================================================================
# DRAW FUNCTIONS
# =============================================================================

def draw_seg(frame, da_mask, ll_mask):
    seg = np.zeros_like(frame)
    seg[da_mask==1] = [0, 255, 0]
    seg[ll_mask==1] = [0, 0, 255]
    mask_any = seg.any(axis=2)
    frame[mask_any] = (frame[mask_any]*0.5 + seg[mask_any]*0.5).astype(np.uint8)
    return frame


def draw_bev_lanes(frame, bev_result):
    """
    Draw ONLY the bottom portion of the lane curves (nearest road area).
    Limits points to bottom 25% of frame height to avoid cluttering full frame.
    """
    if bev_result is None:
        return frame
    h, w   = frame.shape[:2]
    roi_y0 = bev_result["roi_y0"]

    # Only draw lines in bottom 30% of the display frame
    MIN_IMG_Y = int(h * 0.70)

    for key, col in [("lfit",(0,200,255)),("rfit",(0,200,255))]:
        fit = bev_result.get(key)
        if fit is None:
            continue
        # Sample only bottom portion of BEV (near road)
        pts_bev = []
        for y in range(int(BEV_H * 0.75), BEV_H, 12):
            x = int(np.polyval(fit, y - roi_y0))
            x = max(0, min(BEV_W-1, x))
            pts_bev.append([x, y])
        if len(pts_bev) < 2:
            continue
        pts_arr = np.float32(pts_bev).reshape(-1,1,2)
        pts_img = cv2.perspectiveTransform(pts_arr, _M_BEV_INV)
        pts_img = pts_img.reshape(-1,2).astype(int)
        # Filter: only keep points in bottom 30% of frame
        pts_img = pts_img[(pts_img[:,1] >= MIN_IMG_Y) &
                          (pts_img[:,0] >= 0) & (pts_img[:,0] < w) &
                          (pts_img[:,1] >= 0) & (pts_img[:,1] < h)]
        for i in range(len(pts_img)-1):
            p1,p2 = tuple(pts_img[i]), tuple(pts_img[i+1])
            cv2.line(frame, p1, p2, col, 2, cv2.LINE_AA)

    # Lane centre dot only
    cx_bev = bev_result["lane_cx_bev"]
    cpt    = np.float32([[[cx_bev, BEV_H-10]]])
    cimg   = cv2.perspectiveTransform(cpt, _M_BEV_INV)
    cimg   = tuple(cimg.reshape(-1).astype(int))
    if 0<=cimg[0]<w and 0<=cimg[1]<h:
        cv2.circle(frame, cimg, 8, (0,255,100), -1)
        cv2.circle(frame, cimg, 8, (255,255,255), 1)
    return frame


def draw_path_arrow(frame, pp):
    if pp is None:
        return frame
    h, w = frame.shape[:2]
    cx   = w // 2
    cur  = pp["delta_deg"] / 55.0
    pts  = []
    for i in range(1, 18):
        y = h - i*18
        x = int(cx + cur*(i**2)*0.9)
        if 0<=x<w and 0<=y<h:
            pts.append((x,y))
    for i in range(len(pts)-1):
        cv2.line(frame, pts[i], pts[i+1], (0,230,230), 2, cv2.LINE_AA)
    return frame


def draw_obj_box(frame, x1,y1,x2,y2, label, color):
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2,cv2.LINE_AA)
    (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
    cv2.rectangle(frame,(x1,y1-th-7),(x1+tw+4,y1),color,-1)
    cv2.putText(frame,label,(x1+2,y1-4),
                cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1,cv2.LINE_AA)


def draw_bev_inset(frame, bev_img):
    if bev_img is None:
        return frame
    h, w  = frame.shape[:2]
    bw    = int(BEV_W*0.28)
    bh    = int(BEV_H*0.28)
    inset = cv2.resize(bev_img,(bw,bh))
    x0,y0 = w-bw-5, 5
    frame[y0:y0+bh, x0:x0+bw] = inset
    cv2.rectangle(frame,(x0,y0),(x0+bw,y0+bh),(120,120,120),1)
    cv2.putText(frame,"BEV",(x0+3,y0+bh-5),
                cv2.FONT_HERSHEY_SIMPLEX,0.36,(200,200,200),1)
    return frame


def draw_hud(frame, pp, obs, fps, ms):
    h, w = frame.shape[:2]

    # ── Top-left compact panel ────────────────────────────────────────────────
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(268,115),(15,15,15),-1)
    cv2.addWeighted(ov,0.65,frame,0.35,0,frame)
    cv2.rectangle(frame,(0,0),(268,115),(55,55,55),1)

    if pp:
        zcol = pp["zone_col"]
        dcol = pp["dcol"]
        mode = pp["mode"]
        mcol = (180,0,220) if mode=="BAJA" else (160,220,0)
        cv2.putText(frame, f"Steer:{pp['delta_deg']:+.1f}deg",
                    (8,27),cv2.FONT_HERSHEY_SIMPLEX,0.60,dcol,2,cv2.LINE_AA)
        cv2.putText(frame, f"Offset:{pp['lateral_m']:+.3f}m",
                    (8,53),cv2.FONT_HERSHEY_SIMPLEX,0.56,zcol,2,cv2.LINE_AA)
        cv2.putText(frame, f"Ld:{pp['ld_m']:.1f}m  a:{pp['alpha_deg']:+.1f}  {mode}",
                    (8,77),cv2.FONT_HERSHEY_SIMPLEX,0.42,mcol,1,cv2.LINE_AA)
        cv2.putText(frame, f"FPS:{fps:.1f}  {ms:.0f}ms",
                    (8,100),cv2.FONT_HERSHEY_SIMPLEX,0.40,(90,90,90),1,cv2.LINE_AA)
    else:
        cv2.putText(frame,"NO LANE",
                    (8,50),cv2.FONT_HERSHEY_SIMPLEX,0.78,(0,0,255),2,cv2.LINE_AA)
        cv2.putText(frame, f"FPS:{fps:.1f}  {ms:.0f}ms",
                    (8,88),cv2.FONT_HERSHEY_SIMPLEX,0.40,(90,90,90),1,cv2.LINE_AA)

    # ── Steering wheel — bottom-left ──────────────────────────────────────────
    if pp:
        swx,swy,swr = 33, h-38, 26
        cv2.circle(frame,(swx,swy),swr,(75,75,75),2,cv2.LINE_AA)
        cv2.circle(frame,(swx,swy),3,(140,140,140),-1)
        for ao in [0,120,240]:
            a = np.radians(ao)
            cv2.line(frame,(swx,swy),
                     (int(swx+swr*0.80*np.cos(a)),int(swy-swr*0.80*np.sin(a))),
                     (60,60,60),1,cv2.LINE_AA)
        rad = np.radians(-pp["delta_deg"]+90)
        cv2.line(frame,(swx,swy),
                 (int(swx+swr*0.80*np.cos(rad)),int(swy-swr*0.80*np.sin(rad))),
                 pp["dcol"],2,cv2.LINE_AA)

    # ── Centre line ───────────────────────────────────────────────────────────
    cv2.line(frame,(w//2,h),(w//2,h-65),(200,0,200),1,cv2.LINE_AA)

    # Layout from bottom (pixels from bottom edge):
    #   0  – 12 : deviation bar
    #  14  – 42 : GO LEFT/RIGHT/STRAIGHT text
    #  44  – 82 : OBSTACLE banner (only when blocked)

    # ── Deviation bar — very bottom ───────────────────────────────────────────
    bar_w,bar_h = 260,12
    bar_x = (w-bar_w)//2
    bar_y = h - bar_h - 2
    cv2.rectangle(frame,(bar_x,bar_y),(bar_x+bar_w,bar_y+bar_h),(38,38,38),-1)
    cv2.rectangle(frame,(bar_x,bar_y),(bar_x+bar_w,bar_y+bar_h),(72,72,72),1)
    mid_x = bar_x+bar_w//2
    cv2.line(frame,(mid_x,bar_y-1),(mid_x,bar_y+bar_h+1),(130,130,130),1)
    if pp:
        cl = max(-200,min(200,pp["dev_px"]))
        nx = int(mid_x+(cl/200)*(bar_w//2))
        nx = max(bar_x+2,min(bar_x+bar_w-2,nx))
        cv2.rectangle(frame,(nx-4,bar_y+1),(nx+4,bar_y+bar_h-1),pp["zone_col"],-1)
    cv2.putText(frame,"L",(bar_x-11,bar_y+bar_h-1),
                cv2.FONT_HERSHEY_SIMPLEX,0.33,(110,110,110),1)
    cv2.putText(frame,"R",(bar_x+bar_w+3,bar_y+bar_h-1),
                cv2.FONT_HERSHEY_SIMPLEX,0.33,(110,110,110),1)

    # ── Direction text — above deviation bar ──────────────────────────────────
    dir_ty = bar_y - 8     # just above the bar
    if pp:
        col = pp["dcol"]
        if pp["direction"]=="GO STRAIGHT":
            txt = "GO STRAIGHT"
        else:
            side = "LEFT" if pp["delta_deg"]<0 else "RIGHT"
            txt  = f"GO {side}  {abs(pp['delta_deg']):.1f} deg"
        (tw,_),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.95,2)
        tx = (w-tw)//2
        cv2.putText(frame,txt,(tx+1,dir_ty+1),cv2.FONT_HERSHEY_SIMPLEX,0.95,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(frame,txt,(tx,dir_ty),    cv2.FONT_HERSHEY_SIMPLEX,0.95,col,  2,cv2.LINE_AA)
        dir_ty -= 28   # track top of direction text

    # ── Obstacle banner — above direction text with clear gap ─────────────────
    if obs.get("blocked"):
        msg      = f"OBSTACLE! {obs['dodge']}"
        (tw,_),_ = cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,0.82,2)
        bw2,bh2  = tw+22, 36
        bx2      = (w-bw2)//2
        by2      = dir_ty - bh2 - 6     # above direction text, no overlap
        ov2 = frame.copy()
        cv2.rectangle(ov2,(bx2,by2),(bx2+bw2,by2+bh2),(15,15,15),-1)
        cv2.addWeighted(ov2,0.65,frame,0.35,0,frame)
        cv2.rectangle(frame,(bx2,by2),(bx2+bw2,by2+bh2),obs["dcol"],2,cv2.LINE_AA)
        cv2.putText(frame,msg,(bx2+10,by2+bh2-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.82,obs["dcol"],2,cv2.LINE_AA)

    # ── Watermark ─────────────────────────────────────────────────────────────
    cv2.putText(frame,"aBAJA | BEV+Pure Pursuit",
                (w-208,h-16),cv2.FONT_HERSHEY_SIMPLEX,0.36,(55,55,55),1)


# =============================================================================
# MAIN LOOP
# =============================================================================

def run(opt):
    yolop  = YOLOPOnnx(opt.weights)
    yolo8  = YOLOv8Detector(opt.yolo8_weights)

    # Open webcam
    is_cam = str(opt.source).isnumeric()
    if is_cam:
        cap = cv2.VideoCapture(int(opt.source), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(opt.source), cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(opt.source)
    assert cap.isOpened(), f"Cannot open: {opt.source}"

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  IMG_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_H)

    os.makedirs(opt.save_dir, exist_ok=True)

    # CSV log
    log_path   = os.path.join(opt.save_dir, "pure_pursuit_log.csv")
    log_file   = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "frame", "lateral_offset_m", "lookahead_m", "alpha_deg",
        "delta_raw_deg", "delta_smoothed_deg", "direction", "mode"
    ])
    print(f"[aBAJA] Log → {log_path}")

    vid_writer  = None
    fps_display = 0.0
    ms_display  = 0.0
    fps_clock   = time.time()
    fc          = 0
    save_flag   = opt.save_output
    _y8_cache   = []
    _hsv_cache  = []

    print(f"[aBAJA] Source: {opt.source}  |  Q=quit  S=save\n")
    print(f"[aBAJA] Vehicle: WB={WHEELBASE_M}m  Track={TRACK_WIDTH_M}m  MaxSteer={MAX_STEER_DEG}deg")
    print(f"[aBAJA] BEV: {BEV_W}x{BEV_H}  Scale={BEV_M_PER_PX} m/px")
    print(f"[aBAJA] Pure Pursuit: k={PURE_PURSUIT_K}  ld_min={LOOKAHEAD_MIN_M}m  ld_max={LOOKAHEAD_MAX_M}m\n")

    # CAN / Serial output
    can_ser = None
    if opt.can_port and SERIAL_AVAILABLE:
        try:
            can_ser = _serial.Serial(opt.can_port, opt.can_baud, timeout=0.01)
            print("[aBAJA] CAN connected: " + opt.can_port)
        except Exception as e:
            print("[aBAJA] CAN failed: " + str(e))
    elif opt.can_port and not SERIAL_AVAILABLE:
        print("[aBAJA] pyserial not installed. pip install pyserial")

    while True:
        t0 = time.time()
        ret, frame_bgr = cap.read()
        if not ret:
            break

        oh, ow = frame_bgr.shape[:2]

        # Night enhancement
        enhanced = enhance_night(frame_bgr)

        # YOLOP inference
        blob,r,dw,dh,nw,nh = yolop.preprocess(enhanced)
        det_out, da_out, ll_out = yolop.infer(blob)

        # YOLOP detection boxes
        det_t = torch.from_numpy(det_out).float()
        boxes = non_max_suppression(det_t, conf_thres=opt.conf_thres,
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

        # YOLOv8 every 3 frames
        if fc % 3 == 0:
            _y8_cache  = yolo8.detect(enhanced, conf=opt.conf_thres)
            _hsv_cache = detect_hsv(enhanced)

        dets = []
        for (x1,y1,x2,y2,cf,label,col) in _y8_cache:
            draw_obj_box(disp,x1,y1,x2,y2,f"{label} {cf:.2f}",col)
            dets.append((x1,y1,x2,y2,cf,label))
        for (x1,y1,x2,y2,label,col) in _hsv_cache:
            draw_obj_box(disp,x1,y1,x2,y2,label,col)
            dets.append((x1,y1,x2,y2,0.99,label))
        # YOLOP fallback
        for box in boxes:
            bx1,by1,bx2,by2,bconf,_ = box
            bx1,by1,bx2,by2 = int(bx1),int(by1),int(bx2),int(by2)
            if not any(
                max(0,min(bx2,dx2)-max(bx1,dx1))*max(0,min(by2,dy2)-max(by1,dy1)) >
                0.4*(bx2-bx1)*(by2-by1) for (dx1,dy1,dx2,dy2,*_) in dets
            ):
                lbl = "person" if (by2-by1)>oh*0.28 else "vehicle"
                draw_obj_box(disp,bx1,by1,bx2,by2,f"{lbl} {bconf:.2f}",(0,220,255))
                dets.append((bx1,by1,bx2,by2,float(bconf),lbl))

        # BEV auto-calibration — lane lines first, DA fallback
        update_bev_from_da(da_mask, ll_mask)

        # Debug: print ll_mask pixel count every 30 frames
        if fc % 30 == 0:
            ll_px = int(np.count_nonzero(ll_mask))
            da_px = int(np.count_nonzero(da_mask))
            print(f"[BEV] frame={fc}  ll_mask={ll_px}px  da_mask={da_px}px")

        # BEV lane extraction
        bev_result = extract_lane_centre_bev(ll_mask, da_mask)

        # Pure Pursuit
        pp = None
        if bev_result:
            pp = pure_pursuit(bev_result, speed_kmh=opt.speed_kmh)
            # Add turn-ahead detection
            if bev_result.get("lfit") is not None or bev_result.get("rfit") is not None:
                if abs(pp["delta_deg"]) > 8 and abs(pp["delta_deg"] - pp["raw_deg"]) < 2:
                    pp["turn_ahead"] = True
                    pp["far_dir"]    = "TURN LEFT AHEAD" if pp["delta_deg"]<0 else "TURN RIGHT AHEAD"
                else:
                    pp["turn_ahead"] = False
                    pp["far_dir"]    = ""
            disp = draw_bev_lanes(disp, bev_result)
            disp = draw_path_arrow(disp, pp)
            disp = draw_bev_inset(disp, bev_result["bev_display"])

        # Obstacle
        obs = compute_obstacle(dets, ow, oh)

        # FPS
        ms_display = (time.time()-t0)*1000
        fc += 1
        if fc % 10 == 0:
            fps_display = 10.0/(time.time()-fps_clock+1e-9)
            fps_clock   = time.time()

        # HUD
        draw_hud(disp, pp, obs, fps_display, ms_display)

        # CAN / Serial send — format: STEER:<angle>\n
        if can_ser and pp:
            try:
                msg = f"STEER:{pp['delta_deg']:.2f},OFFSET:{pp['lateral_m']:.3f},DIR:{pp['direction']}\n"
                can_ser.write(msg.encode())
            except Exception:
                pass
        # CSV log
        if pp:
            log_writer.writerow([
                fc, pp["lateral_m"], pp["ld_m"], pp["alpha_deg"],
                pp["raw_deg"], pp["delta_deg"], pp["direction"], pp["mode"]
            ])
        else:
            log_writer.writerow([fc,"N/A","N/A","N/A","N/A","N/A","NO_LANE","N/A"])

        cv2.imshow("aBAJA | BEV + Pure Pursuit", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_flag = not save_flag
            print(f"[aBAJA] Save: {'ON' if save_flag else 'OFF'}")
        elif key == ord('b'):
            # Press B to show BEV trapezoid for 2 seconds (non-blocking)
            calib = disp.copy()
            pts   = _bev_src_current.astype(np.int32)
            cv2.polylines(calib,[pts],True,(0,255,255),2)
            labels = ["BL","BR","TR","TL"]
            for i,p in enumerate(pts):
                cv2.circle(calib,tuple(p),7,(0,0,255),-1)
                cv2.putText(calib,labels[i],(p[0]+8,p[1]),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,0),2)
            cv2.imshow("aBAJA | BEV + Pure Pursuit", calib)
            cv2.waitKey(2000)   # show for 2 seconds then continue

        if save_flag:
            if vid_writer is None:
                fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25
                sp = os.path.join(opt.save_dir, "abaja_pp_output.mp4")
                vid_writer = cv2.VideoWriter(
                    sp, cv2.VideoWriter_fourcc(*'mp4v'), fps_cap, (ow,oh))
                print(f"[aBAJA] Saving → {sp}")
            vid_writer.write(disp)

    cap.release()
    if vid_writer:
        vid_writer.release()
    log_file.close()
    cv2.destroyAllWindows()
    print(f"\n[aBAJA] Done. Log → {log_path}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="aBAJA — BEV + Pure Pursuit Pipeline")
    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--weights",       type=str,
                    default=os.path.join(_here,"weights","yolop-640-640.onnx"))
    ap.add_argument("--yolo8-weights", type=str,
                    default=os.path.join(_here,"weights","yolov8n.pt"))
    ap.add_argument("--source",        type=str,   default="2")
    ap.add_argument("--conf-thres",    type=float, default=0.28)
    ap.add_argument("--iou-thres",     type=float, default=0.45)
    ap.add_argument("--speed-kmh",     type=float, default=5.0,
                    help="Estimated vehicle speed for lookahead calculation")
    ap.add_argument("--save-dir",      type=str,   default="inference/abaja_output")
    ap.add_argument("--save-output",   action="store_true")
    ap.add_argument("--can-port",      type=str,   default="",
                    help="Serial port for CAN/steering output e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--can-baud",      type=int,   default=115200,
                    help="Serial baud rate (default 115200)")
    opt = ap.parse_args()
    run(opt)
