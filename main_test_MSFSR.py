import argparse
import cv2
import glob
import numpy as np
from collections import OrderedDict
import os
import torch
import requests
import sys

from models.network_MSFSR import MSFSR as net
from utils import util_calculate_psnr_ssim as util


def _parse_int_list_arg(value, default=None):
    """Parse int list from CLI.

    Supports:
      - None
      - "1,2,3" / "1 2 3" (commas/spaces)
      - "[1,2,3]"
    """
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]

    s = str(value).strip()
    if s == '' or s.lower() == 'none':
        return default
    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]
    parts = [p.strip() for p in s.replace(' ', ',').split(',') if p.strip() != '']
    if len(parts) == 0:
        return default
    return [int(p) for p in parts]


def _parse_window_size_arg(value, default=8):
    # window_size 支持单个值或逗号分隔的列表，例如 "8" 或 "4,8,16" 或 "[8,16,32]"
    if isinstance(value, (list, tuple)):
        lst = [int(x) for x in value]
    else:
        ss = str(value).strip()
        if ss.startswith('[') and ss.endswith(']'):
            ss = ss[1:-1]
        parts = [p.strip() for p in ss.split(',') if p.strip() != '']
        if len(parts) == 0:
            lst = [int(default)]
        else:
            lst = [int(p) for p in parts]
    return lst, max(lst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='classical_sr', help='classical_sr, lightweight_sr, real_sr, '
                                                                         'gray_dn, color_dn, jpeg_car, color_jpeg_car')
    parser.add_argument('--scale', type=int, default=4, help='scale factor: 1, 2, 3, 4, 8')
    parser.add_argument('--noise', type=int, default=15, help='noise level: 15, 25, 50')
    parser.add_argument('--jpeg', type=int, default=40, help='scale factor: 10, 20, 30, 40')
    parser.add_argument('--training_patch_size', type=int, default=128, help='patch size used in training MSFSR.')
    parser.add_argument('--large_model', action='store_true', help='use large model, only provided for real image sr')
    parser.add_argument('--model_path', type=str,
                        default='model_zoo/MSFSR/MSFSR_ClassicalSR_X2_64.pth')
    parser.add_argument('--folder_lq', type=str, default=None, help='input low-quality test image folder')
    parser.add_argument('--folder_gt', type=str, default=None, help='input ground-truth test image folder')
    parser.add_argument('--tile', type=int, default=None,
                        help='Tile size, None for no tile during testing (testing as a whole)')
    parser.add_argument('--tile_overlap', type=int, default=32, help='Overlapping of different tiles')
    parser.add_argument('--save_img_only', default=False, action='store_true', help='save image and do not evaluate')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='output folder to save images; if not set, do not save images')
    parser.add_argument('--dataset_name', type=str, default='', help='optional dataset name to append to log filename')

    # ===== all 配置中采用的控制参数 =====
    parser.add_argument('--window_size', type=str, default='8',
                        help='window size (int) or list (comma-separated), e.g. "8" or "4,8,16"')
    parser.add_argument('--use_mspconv_shallow', action='store_true', default=False,
                        help='enable shallow MSPConv (before transformer backbone)')
    parser.add_argument('--replace_conv_layers', type=str, default=None,
                        help='list of 0/1 flags for replacing conv in RSTB, e.g. "1,1,1,1,1,1"')
    parser.add_argument('--replace_conv_use_bn', action='store_true', default=False,
                        help='use BN in replaced conv blocks')
    parser.add_argument('--use_ffb_tail', action='store_true', default=False,
                        help='enable FFB tail')
    parser.add_argument('--use_resi_agg', action='store_true', default=False,
                        help='enable conv-residual aggregation')

    args = parser.parse_args()

    # 启动日志（如果需要写入模型目录下的 test log）
    setup_logging(args.model_path, args.dataset_name)

    # 解析 window_size 参数为 list 与 max，并把解析结果直接设置回 args.window_size（int 或 list）
    lst, lst_max = _parse_window_size_arg(args.window_size)
    args.window_size_list = lst
    args.window_size_max = lst_max
    args.window_size = lst[0] if len(lst) == 1 else lst

    # 解析 replace_conv_layers
    args.replace_conv_layers = _parse_int_list_arg(args.replace_conv_layers, default=None)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # set up model
    if os.path.exists(args.model_path):
        print(f'loading model from {args.model_path}')
    else:
        raise FileNotFoundError(f"Model file not found: {args.model_path}. Please manually download and specify the correct model parameter path.")

    model = define_model(args)
    model.eval()
    model = model.to(device)

    # setup folder and path
    folder, save_dir, border, window_size = setup(args)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    test_results = OrderedDict()
    test_results['psnr'] = []
    test_results['ssim'] = []
    test_results['psnr_y'] = []
    test_results['ssim_y'] = []
    psnr, ssim, psnr_y, ssim_y = 0, 0, 0, 0

    for idx, path in enumerate(sorted(glob.glob(os.path.join(folder, '*')))):
        # read image
        imgname, img_lq, img_gt = get_image_pair(args, path)  # image to HWC-BGR, float32
        img_lq = np.transpose(img_lq if img_lq.shape[2] == 1 else img_lq[:, :, [2, 1, 0]], (2, 0, 1))  # HCW-BGR to CHW-RGB
        img_lq = torch.from_numpy(img_lq).float().unsqueeze(0).to(device)  # CHW-RGB to NCHW-RGB

        # inference
        with torch.no_grad():
            # pad input image to be a multiple of window_size
            _, _, h_old, w_old = img_lq.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            img_lq = torch.cat([img_lq, torch.flip(img_lq, [2])], 2)[:, :, :h_old + h_pad, :]
            img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, :w_old + w_pad]
            output = test(img_lq, model, args, window_size)

            if args.task == 'compressed_sr':
                output = output[0][..., :h_old * args.scale, :w_old * args.scale]
            else:
                output = output[..., :h_old * args.scale, :w_old * args.scale]

        # save image
        output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        if output.ndim == 3:
            output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))  # CHW-RGB to HCW-BGR
        output = (output * 255.0).round().astype(np.uint8)  # float32 to uint8
        if save_dir is not None:
            cv2.imwrite(os.path.join(save_dir, f'{imgname}_MSFSR.png'), output)

        # evaluate psnr/ssim/psnr_b
        if img_gt is not None:
            img_gt = (img_gt * 255.0).round().astype(np.uint8)  # float32 to uint8
            img_gt = img_gt[:h_old * args.scale, :w_old * args.scale, ...]  # crop gt
            img_gt = np.squeeze(img_gt)

            psnr = util.calculate_psnr(output, img_gt, crop_border=border)
            ssim = util.calculate_ssim(output, img_gt, crop_border=border)
            test_results['psnr'].append(psnr)
            test_results['ssim'].append(ssim)
            if img_gt.ndim == 3:  # RGB image
                psnr_y = util.calculate_psnr(output, img_gt, crop_border=border, test_y_channel=True)
                ssim_y = util.calculate_ssim(output, img_gt, crop_border=border, test_y_channel=True)
                test_results['psnr_y'].append(psnr_y)
                test_results['ssim_y'].append(ssim_y)
            print('Testing {:d} {:20s} - PSNR: {:.2f} dB; SSIM: {:.4f}; PSNR_Y: {:.2f} dB; SSIM_Y: {:.4f}.'
                .format(idx, imgname, psnr, ssim, psnr_y, ssim_y))
        else:
            print('Testing {:d} {:20s}'.format(idx, imgname))

    # summarize psnr/ssim
    if img_gt is not None:
        ave_psnr = sum(test_results['psnr']) / len(test_results['psnr'])
        ave_ssim = sum(test_results['ssim']) / len(test_results['ssim'])
        save_dir_display = save_dir if save_dir is not None else '(no save_dir)'
        print('\n{} \n-- Average PSNR/SSIM(RGB): {:.2f} dB; {:.4f}'.format(save_dir_display, ave_psnr, ave_ssim))
        if img_gt.ndim == 3:
            ave_psnr_y = sum(test_results['psnr_y']) / len(test_results['psnr_y'])
            ave_ssim_y = sum(test_results['ssim_y']) / len(test_results['ssim_y'])
            print('-- Average PSNR_Y/SSIM_Y: {:.2f} dB; {:.4f}'.format(ave_psnr_y, ave_ssim_y))
        # PSNRB metrics removed


def define_model(args):
    # 直接使用解析后的 args.window_size（int 或 list）
    ws = args.window_size
    # 兼容：如果是 JPEG 任务且用户未显式改动（保持默认 '8'），使用历史默认 7
    if args.task in ['jpeg_car', 'color_jpeg_car'] and str(ws).strip() == '8':
        ws = 7

    common_kwargs = dict(
        window_size=ws,
        use_mspconv_shallow=args.use_mspconv_shallow,
        replace_conv_layers=args.replace_conv_layers,
        replace_conv_use_bn=args.replace_conv_use_bn,
        use_ffb_tail=args.use_ffb_tail,
        use_resi_agg=args.use_resi_agg,
    )

    # 001 classical image sr
    if args.task == 'classical_sr':
        model = net(
            upscale=args.scale,
            in_chans=3,
            img_size=args.training_patch_size,
            img_range=1.,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffle',
            resi_connection='1conv',
            **common_kwargs,
        )
        param_key_g = 'params'

    # 002 lightweight image sr
    elif args.task in ['lightweight_sr']:
        model = net(
            upscale=args.scale,
            in_chans=3,
            img_size=64,
            img_range=1.,
            depths=[6, 6, 6, 6],
            embed_dim=60,
            num_heads=[6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffledirect',
            resi_connection='1conv',
            **common_kwargs,
        )
        param_key_g = 'params'

    elif args.task == 'compressed_sr':
        model = net(
            upscale=args.scale,
            in_chans=3,
            img_size=args.training_patch_size,
            img_range=1.,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffle_aux',
            resi_connection='1conv',
            **common_kwargs,
        )
        param_key_g = 'params'

    # 003 real-world image sr
    elif args.task == 'real_sr':
        if not args.large_model:
            model = net(
                upscale=args.scale,
                in_chans=3,
                img_size=64,
                img_range=1.,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler='nearest+conv',
                resi_connection='1conv',
                **common_kwargs,
            )
        else:
            model = net(
                upscale=args.scale,
                in_chans=3,
                img_size=64,
                img_range=1.,
                depths=[6, 6, 6, 6, 6, 6, 6, 6, 6],
                embed_dim=240,
                num_heads=[8, 8, 8, 8, 8, 8, 8, 8, 8],
                mlp_ratio=2,
                upsampler='nearest+conv',
                resi_connection='3conv',
                **common_kwargs,
            )
        param_key_g = 'params_ema'

    # 006 grayscale JPEG compression artifact reduction
    elif args.task == 'jpeg_car':
        model = net(
            upscale=1,
            in_chans=1,
            img_size=126,
            img_range=255.,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='',
            resi_connection='1conv',
            **common_kwargs,
        )
        param_key_g = 'params'

    # 006 color JPEG compression artifact reduction
    elif args.task == 'color_jpeg_car':
        model = net(
            upscale=1,
            in_chans=3,
            img_size=126,
            img_range=255.,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='',
            resi_connection='1conv',
            **common_kwargs,
        )
        param_key_g = 'params'

    else:
        raise ValueError(f'Unsupported task: {args.task}')

    pretrained_model = torch.load(args.model_path)
    model.load_state_dict(
        pretrained_model[param_key_g] if param_key_g in pretrained_model.keys() else pretrained_model,
        strict=True
    )
    return model


def setup(args):
    save_dir = args.save_dir

    # 001 classical image sr/ 002 lightweight image sr / compressed_sr
    if args.task in ['classical_sr', 'lightweight_sr', 'compressed_sr']:
        if args.save_img_only:
            folder = args.folder_lq
        else:
            folder = args.folder_gt
        border = args.scale
        # 使用解析后的最大 window_size，用于 pad/tile 检查
        window_size = getattr(args, 'window_size_max', 8)

    # 003 real-world image sr
    elif args.task in ['real_sr']:
        folder = args.folder_lq
        border = 0
        window_size = getattr(args, 'window_size_max', 8)

    # JPEG compression artifact reduction
    elif args.task in ['jpeg_car', 'color_jpeg_car']:
        folder = args.folder_gt
        border = 0
        # JPEG 默认窗口为 7；如果用户传入单个 8（默认行为）仍保留 7，否则使用解析后的最大值
        window_size = 7 if str(args.window_size).strip() == '8' else getattr(args, 'window_size_max', 7)

    else:
        raise ValueError(f'Unsupported task: {args.task}')

    return folder, save_dir, border, window_size


def get_image_pair(args, path):
    (imgname, imgext) = os.path.splitext(os.path.basename(path))

    # 001 classical image sr/ 002 lightweight image sr (load lq-gt image pairs)
    if args.task in ['classical_sr', 'lightweight_sr']:
        if args.save_img_only:
            img_gt = None
            img_lq = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.
        else:
            img_gt = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.
            # 读取没有 x{scale} 后缀的 LR 文件名：{folder_lq}/{imgname}{imgext}
            img_lq_path = os.path.join(args.folder_lq, f'{imgname}{imgext}')
            # 如果不存在，则回退到旧的带 x{scale} 后缀命名
            if not os.path.exists(img_lq_path):
                img_lq_path = os.path.join(args.folder_lq, f'{imgname}x{args.scale}{imgext}')
            img_lq = cv2.imread(img_lq_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.

    elif args.task in ['compressed_sr']:
        if args.save_img_only:
            img_gt = None
            img_lq = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.
        else:
            img_gt = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.
            img_lq = cv2.imread(f'{args.folder_lq}/{imgname}.jpg', cv2.IMREAD_COLOR).astype(
                np.float32) / 255.

    # 003 real-world image sr (load lq image only)
    elif args.task in ['real_sr', 'lightweight_sr_infer']:
        img_gt = None
        img_lq = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.

    # 006 grayscale JPEG compression artifact reduction (load gt image and generate lq image on-the-fly)
    elif args.task in ['jpeg_car']:
        img_gt = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img_gt.ndim != 2:
            img_gt = util.bgr2ycbcr(img_gt, y_only=True)
        result, encimg = cv2.imencode('.jpg', img_gt, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg])
        img_lq = cv2.imdecode(encimg, 0)
        img_gt = np.expand_dims(img_gt, axis=2).astype(np.float32) / 255.
        img_lq = np.expand_dims(img_lq, axis=2).astype(np.float32) / 255.

    # color JPEG compression artifact reduction
    elif args.task in ['color_jpeg_car']:
        img_gt = cv2.imread(path)
        result, encimg = cv2.imencode('.jpg', img_gt, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg])
        img_lq = cv2.imdecode(encimg, 1)
        img_gt = img_gt.astype(np.float32) / 255.
        img_lq = img_lq.astype(np.float32) / 255.

    else:
        raise ValueError(f'Unsupported task: {args.task}')

    return imgname, img_lq, img_gt


def test(img_lq, model, args, window_size):
    if args.tile is None:
        # test the image as a whole
        output = model(img_lq)
    else:
        # test the image tile by tile
        b, c, h, w = img_lq.size()
        tile = min(args.tile, h, w)
        assert tile % window_size == 0, "tile size should be a multiple of window_size"
        tile_overlap = args.tile_overlap
        sf = args.scale

        stride = tile - tile_overlap
        h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
        w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
        E = torch.zeros(b, c, h*sf, w*sf).type_as(img_lq)
        W = torch.zeros_like(E)

        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                in_patch = img_lq[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
                out_patch = model(in_patch)
                out_patch_mask = torch.ones_like(out_patch)

                E[..., h_idx*sf:(h_idx+tile)*sf, w_idx*sf:(w_idx+tile)*sf].add_(out_patch)
                W[..., h_idx*sf:(h_idx+tile)*sf, w_idx*sf:(w_idx+tile)*sf].add_(out_patch_mask)
        output = E.div_(W)

    return output


# 新增：将 stdout/stderr 同步到控制台+文件
def setup_logging(model_path, dataset_name=''):
    """
    Create a log file next to model_path named {model_filename_without_ext}_test.log
    If dataset_name is provided, use {model_filename_without_ext}_{dataset_name}_test.log
    and tee sys.stdout and sys.stderr to both console and that file.
    """
    import os
    import sys
    import datetime

    model_basename = os.path.basename(model_path)
    model_name_no_ext = os.path.splitext(model_basename)[0]
    # sanitize dataset_name (remove spaces)
    dname = (dataset_name or '').strip().replace(' ', '_')
    log_dir = os.path.dirname(model_path) or '.'
    os.makedirs(log_dir, exist_ok=True)
    if dname:
        log_filename = f"{model_name_no_ext}_{dname}_test.log"
    else:
        log_filename = f"{model_name_no_ext}_test.log"
    log_path = os.path.join(log_dir, log_filename)
    # open in append mode
    try:
        log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
    except Exception:
        return

    class Tee(object):
        def __init__(self, *files):
            self.files = files

        def write(self, data):
            for f in self.files:
                try:
                    f.write(data)
                except Exception:
                    pass

        def flush(self):
            for f in self.files:
                try:
                    f.flush()
                except Exception:
                    pass

    # 替换 stdout/stderr
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    # 写入启动头信息
    print(f"\n--- Logging started: {datetime.datetime.now().isoformat()} ---")
    print(f"Log file: {os.path.abspath(log_path)}\n")


if __name__ == '__main__':
    main()
