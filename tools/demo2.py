# =========================================================
# YOLOP + SMART OPENCV HYBRID LANE DETECTION
# Optimized for Indian roads, sunlight and shadows
# =========================================================

import argparse
import os, sys
import shutil
import time
from pathlib import Path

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
# MAIN DETECT FUNCTION
# =========================================================

def detect(cfg, opt):

    logger, _, _ = create_logger(
        cfg,
        cfg.LOG_DIR,
        'demo'
    )

    device = select_device(
        logger,
        opt.device
    )

    # =====================================================
    # OUTPUT FOLDER
    # =====================================================

    if os.path.exists(opt.save_dir):

        try:
            shutil.rmtree(opt.save_dir)

        except PermissionError:

            print("Output folder busy, creating new folder")

            opt.save_dir = (
                opt.save_dir
                + "_"
                + str(int(time.time()))
            )

    os.makedirs(opt.save_dir, exist_ok=True)

    half = device.type != 'cpu'

    # =====================================================
    # LOAD MODEL
    # =====================================================

    model = get_net(cfg)

    weights_path = (
        opt.weights[0]
        if isinstance(opt.weights, list)
        else opt.weights
    )

    checkpoint = torch.load(
        weights_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint['state_dict']
    )

    model = model.to(device)

    if half:
        model.half()

    # =====================================================
    # DATASET
    # =====================================================

    if opt.source.isnumeric():

        cudnn.benchmark = True

        dataset = LoadStreams(
            opt.source,
            img_size=opt.img_size
        )

    else:

        dataset = LoadImages(
            opt.source,
            img_size=opt.img_size
        )

    names = (
        model.module.names
        if hasattr(model, 'module')
        else model.names
    )

    colors = [
        [random.randint(0, 255) for _ in range(3)]
        for _ in range(len(names))
    ]

    t0 = time.time()

    img = torch.zeros(
        (1, 3, opt.img_size, opt.img_size),
        device=device
    )

    if device.type != 'cpu':
        _ = model(img.half() if half else img)

    model.eval()

    inf_time = AverageMeter()
    nms_time = AverageMeter()

    # =====================================================
    # MAIN LOOP
    # =====================================================

    for i, (
        path,
        img,
        img_det,
        vid_cap,
        shapes
    ) in tqdm(
        enumerate(dataset),
        total=len(dataset)
    ):

        img = transform(img).to(device)

        img = img.half() if half else img.float()

        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # =================================================
        # MODEL INFERENCE
        # =================================================

        t1 = time_synchronized()

        det_out, da_seg_out, ll_seg_out = model(img)

        t2 = time_synchronized()

        inf_out, _ = det_out

        inf_time.update(
            t2 - t1,
            img.size(0)
        )

        # =================================================
        # NMS
        # =================================================

        t3 = time_synchronized()

        det_pred = non_max_suppression(
            inf_out,
            conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres,
            classes=None,
            agnostic=False
        )

        t4 = time_synchronized()

        nms_time.update(
            t4 - t3,
            img.size(0)
        )

        det = det_pred[0]

        _, _, height, width = img.shape

        pad_w, pad_h = shapes[1][1]

        pad_w = int(pad_w)
        pad_h = int(pad_h)

        ratio = shapes[1][0][1]

        # =================================================
        # DRIVABLE AREA
        # =================================================

        da_predict = da_seg_out[
            :,
            :,
            pad_h:(height - pad_h),
            pad_w:(width - pad_w)
        ]

        da_seg_mask = torch.nn.functional.interpolate(
            da_predict,
            scale_factor=int(1 / ratio),
            mode='bilinear'
        )

        _, da_seg_mask = torch.max(
            da_seg_mask,
            1
        )

        da_seg_mask = (
            da_seg_mask
            .int()
            .squeeze()
            .cpu()
            .numpy()
        )

        # =================================================
        # LANE SEGMENTATION
        # =================================================

        ll_predict = ll_seg_out[
            :,
            :,
            pad_h:(height - pad_h),
            pad_w:(width - pad_w)
        ]

        ll_seg_mask = torch.nn.functional.interpolate(
            ll_predict,
            scale_factor=int(1 / ratio),
            mode='bilinear'
        )

        _, ll_seg_mask = torch.max(
            ll_seg_mask,
            1
        )

        ll_seg_mask = (
            ll_seg_mask
            .int()
            .squeeze()
            .cpu()
            .numpy()
        )

        # =================================================
        # RESIZE MASKS
        # =================================================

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

        # =================================================
        # YOLOP ROAD OVERLAY
        # =================================================

        img_det = show_seg_result(
            img_det,
            (da_seg_mask, ll_seg_mask),
            None,
            None,
            is_demo=True
        )

        # =================================================
        # SMART OPENCV LANE DETECTION
        # =================================================

        frame = img_det.copy()

        # Convert to HLS
        hls = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HLS
        )

        # =================================================
        # WHITE LANE MASK
        # =================================================

        lower_white = np.array([0, 180, 0])
        upper_white = np.array([255, 255, 255])

        white_mask = cv2.inRange(
            hls,
            lower_white,
            upper_white
        )

        # =================================================
        # YELLOW LANE MASK
        # =================================================

        lower_yellow = np.array([15, 30, 115])
        upper_yellow = np.array([35, 204, 255])

        yellow_mask = cv2.inRange(
            hls,
            lower_yellow,
            upper_yellow
        )

        lane_mask = cv2.bitwise_or(
            white_mask,
            yellow_mask
        )

        # =================================================
        # BLUR
        # =================================================

        blur = cv2.GaussianBlur(
            lane_mask,
            (5, 5),
            0
        )

        # =================================================
        # CANNY
        # =================================================

        edges = cv2.Canny(
            blur,
            50,
            150
        )

        # =================================================
        # ROI MASK
        # =================================================

        mask = np.zeros_like(edges)

        height_img, width_img = edges.shape

        polygon = np.array([[

            (0, height_img),

            (0, int(height_img * 0.60)),

            (int(width_img * 0.35), int(height_img * 0.45)),

            (int(width_img * 0.65), int(height_img * 0.45)),

            (width_img, int(height_img * 0.60)),

            (width_img, height_img)

        ]], np.int32)

        cv2.fillPoly(
            mask,
            polygon,
            255
        )

        roi = cv2.bitwise_and(
            edges,
            mask
        )

        # =================================================
        # HOUGH TRANSFORM
        # =================================================

        lines = cv2.HoughLinesP(
            roi,
            1,
            np.pi / 180,
            threshold=60,
            minLineLength=60,
            maxLineGap=80
        )

        # =================================================
        # DRAW ONLY REAL LANES
        # =================================================

        if lines is not None:

            left_lines = []
            right_lines = []

            for line in lines:

                x1, y1, x2, y2 = line[0]

                if x2 - x1 == 0:
                    continue

                slope = (y2 - y1) / (x2 - x1)

                # Ignore horizontal lines
                if abs(slope) < 0.4:
                    continue

                # Ignore too vertical lines
                if abs(slope) > 5:
                    continue

                # LEFT LANE
                if slope < 0:

                    left_lines.append(
                        (x1, y1, x2, y2)
                    )

                # RIGHT LANE
                else:

                    right_lines.append(
                        (x1, y1, x2, y2)
                    )

            # =================================================
            # DRAW LEFT LANE
            # =================================================

            for line in left_lines:

                x1, y1, x2, y2 = line

                cv2.line(
                    img_det,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    5
                )

            # =================================================
            # DRAW RIGHT LANE
            # =================================================

            for line in right_lines:

                x1, y1, x2, y2 = line

                cv2.line(
                    img_det,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    5
                )

        # =================================================
        # OBJECT DETECTION BOXES
        # =================================================

        if len(det):

            det[:, :4] = scale_coords(
                img.shape[2:],
                det[:, :4],
                img_det.shape
            ).round()

            for *xyxy, conf, cls in reversed(det):

                label_det_pred = (
                    f'{names[int(cls)]} {conf:.2f}'
                )

                plot_one_box(
                    xyxy,
                    img_det,
                    label=label_det_pred,
                    color=colors[int(cls)],
                    line_thickness=2
                )

        # =================================================
        # DISPLAY
        # =================================================

        cv2.imshow(
            "YOLOP LIVE",
            img_det
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

    print(
        'Done. (%.3fs)'
        % (time.time() - t0)
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--weights',
        nargs='+',
        type=str,
        default='weights/End-to-end.pth'
    )

    parser.add_argument(
        '--source',
        type=str,
        default='road.mp4'
    )

    parser.add_argument(
        '--img-size',
        type=int,
        default=640
    )

    parser.add_argument(
        '--conf-thres',
        type=float,
        default=0.25
    )

    parser.add_argument(
        '--iou-thres',
        type=float,
        default=0.45
    )

    parser.add_argument(
        '--device',
        default='cpu'
    )

    parser.add_argument(
        '--save-dir',
        type=str,
        default='inference/final_output'
    )

    opt = parser.parse_args()

    with torch.no_grad():
        detect(cfg, opt)