import matplotlib.pyplot as plt
import cv2
import numpy as np
import random


def plot_img_and_mask(img, mask, index, epoch, save_dir):
    classes = mask.shape[2] if len(mask.shape) > 2 else 1
    fig, ax = plt.subplots(1, classes + 1)

    ax[0].set_title('Input image')
    ax[0].imshow(img)

    if classes > 1:
        for i in range(classes):
            ax[i + 1].set_title(f'Output mask (class {i + 1})')
            ax[i + 1].imshow(mask[:, :, i])
    else:
        ax[1].set_title('Output mask')
        ax[1].imshow(mask)

    plt.xticks([])
    plt.yticks([])
    plt.savefig(save_dir + "/batch_{}_{}_seg.png".format(epoch, index))
    plt.close()


def show_seg_result(img, result, index, epoch, save_dir=None, is_ll=False, palette=None, is_demo=False, is_gt=False):

    img = img.copy()

    if palette is None:
        palette = np.random.randint(0, 255, size=(3, 3))

    palette[0] = [0, 0, 0]
    palette[1] = [0, 255, 0]
    palette[2] = [255, 0, 0]

    if not is_demo:
        color_seg = np.zeros((result.shape[0], result.shape[1], 3), dtype=np.uint8)

        for label, color in enumerate(palette):
            color_seg[result == label] = color

    else:
        da_mask = result[0]
        ll_mask = result[1]

        color_seg = np.zeros((da_mask.shape[0], da_mask.shape[1], 3), dtype=np.uint8)

        color_seg[da_mask == 1] = [0, 255, 0]
        color_seg[ll_mask == 1] = [255, 0, 0]

    # convert RGB → BGR
    color_seg = color_seg[..., ::-1]

    # 🔥 CRITICAL FIX
    img = cv2.resize(img, (color_seg.shape[1], color_seg.shape[0]))

    # blend safely
    img = cv2.addWeighted(img, 0.5, color_seg, 0.5, 0)

    return img
    img = img.copy()

    if palette is None:
        palette = np.random.randint(0, 255, size=(3, 3))

    palette[0] = [0, 0, 0]
    palette[1] = [0, 255, 0]
    palette[2] = [255, 0, 0]
    palette = np.array(palette)

    assert palette.shape[0] == 3
    assert palette.shape[1] == 3
    assert len(palette.shape) == 2

    if not is_demo:
        color_seg = np.zeros((result.shape[0], result.shape[1], 3), dtype=np.uint8)

        for label, color in enumerate(palette):
            color_seg[result == label, :] = color

    else:
        da_mask = result[0]
        ll_mask = result[1]

        color_seg = np.zeros((da_mask.shape[0], da_mask.shape[1], 3), dtype=np.uint8)

        # drivable area = green
        color_seg[da_mask == 1] = [0, 255, 0]

        # lane line = red
        color_seg[ll_mask == 1] = [255, 0, 0]

    # RGB to BGR for OpenCV
    color_seg = color_seg[..., ::-1]

    # IMPORTANT FIX: resize segmentation overlay to image size
    if color_seg.shape[:2] != img.shape[:2]:
        color_seg = cv2.resize(
            color_seg,
            (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    color_mask = np.mean(color_seg, axis=2)

    img[color_mask != 0] = (
        img[color_mask != 0] * 0.5 +
        color_seg[color_mask != 0] * 0.5
    )

    img = img.astype(np.uint8)

    if is_demo:
        return img

    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_LINEAR)

    if not is_gt:
        if not is_ll:
            cv2.imwrite(save_dir + "/batch_{}_{}_da_segresult.png".format(epoch, index), img)
        else:
            cv2.imwrite(save_dir + "/batch_{}_{}_ll_segresult.png".format(epoch, index), img)
    else:
        if not is_ll:
            cv2.imwrite(save_dir + "/batch_{}_{}_da_seg_gt.png".format(epoch, index), img)
        else:
            cv2.imwrite(save_dir + "/batch_{}_{}_ll_seg_gt.png".format(epoch, index), img)

    return img


def plot_one_box(x, img, color=None, label=None, line_thickness=None):
    tl = line_thickness or round(0.0001 * (img.shape[0] + img.shape[1]) / 2) + 1

    color = color or [random.randint(0, 255) for _ in range(3)]

    c1 = (int(x[0]), int(x[1]))
    c2 = (int(x[2]), int(x[3]))

    cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)


if __name__ == "__main__":
    pass