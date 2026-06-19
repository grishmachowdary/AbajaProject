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


normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])


def make_lane_continuous(ll_seg_mask):
    lane = ll_seg_mask.astype(np.uint8) * 255

    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 25))
    lane = cv2.morphologyEx(lane, cv2.MORPH_CLOSE, kernel1, iterations=2)

    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lane = cv2.dilate(lane, kernel2, iterations=1)

    lane = cv2.GaussianBlur(lane, (5, 5), 0)

    _, lane = cv2.threshold(lane, 80, 1, cv2.THRESH_BINARY)
    return lane.astype(np.uint8)


def detect(cfg, opt):
    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'demo')
    device = select_device(logger, opt.device)

    # Safe output folder handling
    if os.path.exists(opt.save_dir):
        try:
            shutil.rmtree(opt.save_dir)
        except PermissionError:
            print("Output folder is in use. Creating new output folder.")
            opt.save_dir = opt.save_dir + "_" + str(int(time.time()))

    os.makedirs(opt.save_dir, exist_ok=True)

    half = device.type != 'cpu'

    model = get_net(cfg)

    weights_path = opt.weights[0] if isinstance(opt.weights, list) else opt.weights
    checkpoint = torch.load(weights_path, map_location=device)

    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)

    if half:
        model.half()

    if opt.source.isnumeric():
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)

    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(names))]

    t0 = time.time()
    vid_path, vid_writer = None, None

    img = torch.zeros((1, 3, opt.img_size, opt.img_size), device=device)

    if device.type != 'cpu':
        _ = model(img.half() if half else img)

    model.eval()

    inf_time = AverageMeter()
    nms_time = AverageMeter()

    for i, (path, img, img_det, vid_cap, shapes) in tqdm(enumerate(dataset), total=len(dataset)):
        img = transform(img).to(device)
        img = img.half() if half else img.float()

        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        t1 = time_synchronized()
        det_out, da_seg_out, ll_seg_out = model(img)
        t2 = time_synchronized()

        inf_out, _ = det_out
        inf_time.update(t2 - t1, img.size(0))

        t3 = time_synchronized()
        det_pred = non_max_suppression(
            inf_out,
            conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres,
            classes=None,
            agnostic=False
        )
        t4 = time_synchronized()

        nms_time.update(t4 - t3, img.size(0))
        det = det_pred[0]

        save_path = (
            str(opt.save_dir + '/' + Path(path).name)
            if dataset.mode != 'stream'
            else str(opt.save_dir + '/web.mp4')
        )

        _, _, height, width = img.shape

        pad_w, pad_h = shapes[1][1]
        pad_w = int(pad_w)
        pad_h = int(pad_h)
        ratio = shapes[1][0][1]

        # Drivable area
        da_predict = da_seg_out[:, :, pad_h:(height - pad_h), pad_w:(width - pad_w)]
        da_seg_mask = torch.nn.functional.interpolate(
            da_predict,
            scale_factor=int(1 / ratio),
            mode='bilinear'
        )

        _, da_seg_mask = torch.max(da_seg_mask, 1)
        da_seg_mask = da_seg_mask.int().squeeze().cpu().numpy()

        # Lane line
        ll_predict = ll_seg_out[:, :, pad_h:(height - pad_h), pad_w:(width - pad_w)]
        ll_seg_mask = torch.nn.functional.interpolate(
            ll_predict,
            scale_factor=int(1 / ratio),
            mode='bilinear'
        )

        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()

        # Resize masks to original frame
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

        # Make lane line continuous
        ll_seg_mask = make_lane_continuous(ll_seg_mask)

        img_det = show_seg_result(
            img_det,
            (da_seg_mask, ll_seg_mask),
            None,
            None,
            is_demo=True
        )

        # Object detection boxes
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img_det.shape).round()

            for *xyxy, conf, cls in reversed(det):
                label_det_pred = f'{names[int(cls)]} {conf:.2f}'
                plot_one_box(
                    xyxy,
                    img_det,
                    label=label_det_pred,
                    color=colors[int(cls)],
                    line_thickness=2
                )

        if dataset.mode == 'images':
            cv2.imwrite(save_path, img_det)

        elif dataset.mode == 'video':
            if vid_path != save_path:
                vid_path = save_path

                if isinstance(vid_writer, cv2.VideoWriter):
                    vid_writer.release()

                fourcc = 'mp4v'
                fps = vid_cap.get(cv2.CAP_PROP_FPS)

                if fps == 0 or fps is None:
                    fps = 25

                h, w = img_det.shape[:2]

                vid_writer = cv2.VideoWriter(
                    save_path,
                    cv2.VideoWriter_fourcc(*fourcc),
                    fps,
                    (w, h)
                )

            vid_writer.write(img_det)

        else:
            cv2.imshow("YOLOP LIVE", img_det)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    if isinstance(vid_writer, cv2.VideoWriter):
        vid_writer.release()

    cv2.destroyAllWindows()

    print('Results saved to %s' % Path(opt.save_dir))
    print('Done. (%.3fs)' % (time.time() - t0))
    print('inf : (%.4fs/frame)   nms : (%.4fs/frame)' % (inf_time.avg, nms_time.avg))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--weights', nargs='+', type=str, default='weights/End-to-end.pth')
    parser.add_argument('--source', type=str, default='inference/videos')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf-thres', type=float, default=0.25)
    parser.add_argument('--iou-thres', type=float, default=0.45)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--save-dir', type=str, default='inference/final_output')
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--update', action='store_true')

    opt = parser.parse_args()

    with torch.no_grad():
        detect(cfg, opt)