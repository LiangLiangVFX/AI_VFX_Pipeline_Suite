# -*- coding: utf-8 -*-
"""
BiRefNet 高清全自动万物/发丝抠像执行器 (动态比例 + 16-bit Alpha 升级版)
- 优先加载 BiRefNet_dynamic-matting，严格保持原始长宽比 (32px 对齐，不压扁 16:9 画面)
- 若未安装 dynamic 权重则无缝回退至 BiRefNet_HR-matting
- 兼容 PNG/JPG/TIF 与线性 EXR 输入，输出 16-bit 无损灰度 PNG Alpha（消除暗部阶梯断层）
"""
import os
import sys
import argparse
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SUITE_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if SUITE_ROOT not in sys.path:
    sys.path.insert(0, SUITE_ROOT)

import suite_common as sc
import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="实拍拆帧图片序列文件夹")
    parser.add_argument("--output", required=True, help="输出文件夹路径")
    parser.add_argument("--prefix", default="birefnet", help="输出文件名前缀")
    parser.add_argument("--res", type=int, default=2048, help="推理长边分辨率 (1024=高速, 1536=均衡, 2048=极致发丝)")
    parser.add_argument("--model_type", default="dynamic", choices=["hr", "dynamic"], help="dynamic=原比例不压扁宽屏(推荐); hr=1:1方形特写精抠")
    parser.add_argument("--seq_pattern", default="", help="可选：源文件名模板 (如 shot_####.exr) 用于精确过滤目录序列")
    parser.add_argument("--input_colorspace", default="auto", choices=["auto", "logc"], help="输入色彩空间 (auto=标准直读; logc=内存秒解ARRI AlexaV3LogC转Linear/sRGB)")
    parser.add_argument("--first_frame", type=int, default=0, help="可选：起始帧过滤")
    parser.add_argument("--last_frame", type=int, default=0, help="可选：结束帧过滤")
    parser.add_argument("--start_at", type=int, default=0, help="从指定帧号开始往后重算 (0代表全序列)")
    parser.add_argument("--no_open", action="store_true", help="跑完后不自动弹出输出文件夹")
    args = parser.parse_args()

    input_dir = args.input.strip().strip('"')
    output_dir = args.output.strip().strip('"')
    os.makedirs(output_dir, exist_ok=True)

    all_files, seq_first_frame = sc.collect_image_sequence(
        input_dir, seq_pattern=args.seq_pattern, first_frame=args.first_frame, last_frame=args.last_frame
    )
    offset_idx = 0
    if args.start_at > seq_first_frame:
        offset_idx = min(args.start_at - seq_first_frame, len(all_files) - 1)
    files = all_files[offset_idx:]
    start_frame = seq_first_frame + offset_idx
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, is_dynamic, model_label = sc.load_birefnet_model(device, prefer_dynamic=(args.model_type == "dynamic"))

    print("=================================================================")
    print(f"     {model_label} 全自动高清万物/发丝抠像引擎启动")
    print("=================================================================")
    print(f"• 输入序列目录: {input_dir}")
    print(f"• 输出目标目录: {output_dir}")
    print(f"• 模型长边精度: {args.res}px ({'保持原比例 32x 对齐' if is_dynamic else '标准方形推理'})")
    print(f"• 推理计算设备: {device}")

    if offset_idx == 0:
        for old_f in os.listdir(output_dir):
            if old_f.startswith(f"{args.prefix}_alpha_"):
                try:
                    os.remove(os.path.join(output_dir, old_f))
                except Exception:
                    pass
    else:
        print(f"• [局部补救] 保留 {seq_first_frame}~{start_frame - 1} 帧，从第 {start_frame} 帧开始重算")

    print(f">> 开始全序列 16-bit 高清抠像，共 {len(files)} 帧...")
    for idx, fname in enumerate(tqdm(files, desc="BiRefNet 实时进度", ascii=False)):
        fpath = os.path.join(input_dir, fname)
        pil_img = sc.load_image_as_srgb_pil(fpath, input_colorspace=args.input_colorspace)
        alpha_01 = sc.infer_birefnet_alpha(
            model, pil_img, device, target_long_side=args.res, is_dynamic=is_dynamic
        )
        f_num = start_frame + idx
        alpha_out = os.path.join(output_dir, f"{args.prefix}_alpha_{f_num:04d}.png")
        sc.save_alpha_16bit_png(alpha_01, alpha_out)

    print("-----------------------------------------------------------------")
    print(f">> [OK] {model_label} 16-bit 发丝 Alpha 输出完成: {output_dir}")
    print("-----------------------------------------------------------------")

    if not args.no_open:
        sc.open_dir_in_explorer(output_dir)


if __name__ == "__main__":
    main()
