"""Proxy downstream evaluation: vein saliency detection and 1:N NIR gallery matching.

Compares three probe sources on the same held-out test pairs:
  1) RGB input
  2) Vanilla Pix2Pix outputs
  3) Ours (Gabor-regularized Pix2Pix) outputs

Example:
  python scripts/eval_downstream/evaluate.py \
    --test_dataroot path/to/dataset/test \
    --ours_results ./results/mend/test_45/images \
    --pix2pix_results ./results/pix2pix_baseline/test_45/images \
    --output_dir ./results/downstream_eval
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from vein_utils import (  # noqa: E402
    aggregate_metrics,
    extract_vein_feature,
    read_rgb_image,
    resize_to_match,
    saliency_metrics,
    split_aligned_ab,
    subject_id_from_name,
    topk_accuracy,
)
from data.image_folder import make_dataset  # noqa: E402


def resolve_test_dataroot(args):
    """Resolve test image folder from --test_dataroot or --dataroot/--phase."""
    if args.test_dataroot:
        return args.test_dataroot
    if args.dataroot:
        test_dir = os.path.join(args.dataroot, args.phase)
        if not os.path.isdir(test_dir):
            raise RuntimeError(f'Test folder not found: {test_dir}')
        return test_dir
    raise RuntimeError('Provide --test_dataroot or both --dataroot and --phase.')


def parse_args():
    parser = argparse.ArgumentParser(description='Proxy downstream vein evaluation')
    parser.add_argument('--test_dataroot', type=str, default=None,
                        help='Aligned test folder containing AB concatenated images')
    parser.add_argument('--dataroot', type=str, default=None,
                        help='Dataset root; uses <dataroot>/<phase> when --test_dataroot is omitted')
    parser.add_argument('--phase', type=str, default='test',
                        help='Phase subfolder under --dataroot (default: test)')
    parser.add_argument('--ours_results', type=str, required=True,
                        help='Folder with our method outputs (*_fake.png from test.py)')
    parser.add_argument('--pix2pix_results', type=str, required=True,
                        help='Folder with vanilla Pix2Pix outputs (*_fake.png)')
    parser.add_argument('--output_dir', type=str, default='./results/downstream_eval',
                        help='Where to save metrics, table, and visualizations')
    parser.add_argument('--id_regex', type=str, default=None,
                        help='Optional regex to extract subject id from filename')
    parser.add_argument('--fake_suffix', type=str, default='_fake',
                        help='Suffix before extension for generated images, e.g. name_fake.png')
    parser.add_argument('--save_vis', action='store_true',
                        help='Save saliency visualization panels')
    return parser.parse_args()


def find_generated_image(results_dir, ab_path, fake_suffix='_fake'):
    """Map AB pair path to generated fake image path."""
    stem = os.path.splitext(os.path.basename(ab_path))[0]
    for ext in ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'):
        candidate = os.path.join(results_dir, f'{stem}{fake_suffix}{ext}')
        if os.path.isfile(candidate):
            return candidate
    return None


def evaluate_method(method_name, probe_images, nir_refs, subject_ids):
    """Run saliency + 1:N matching for one probe source."""
    saliency_records = []
    query_feats = []
    gallery_feats = []

    for probe_rgb, nir_rgb, sid in zip(probe_images, nir_refs, subject_ids):
        saliency_records.append(saliency_metrics(probe_rgb, nir_rgb))
        query_feats.append(extract_vein_feature(probe_rgb))
        gallery_feats.append(extract_vein_feature(nir_rgb))

    saliency_summary = aggregate_metrics([
        {
            'f1': m['f1'],
            'iou': m['iou'],
            'dice': m['dice'],
            'precision': m['precision'],
            'recall': m['recall'],
            'vci': m['vci'],
        }
        for m in saliency_records
    ])
    matching_summary = topk_accuracy(subject_ids, subject_ids,
                                     np.asarray(query_feats), np.asarray(gallery_feats),
                                     topk=(1, 5))

    return {
        'method': method_name,
        'num_samples': len(probe_images),
        'saliency': saliency_summary,
        'matching': matching_summary,
        'records': saliency_records,
    }


def save_visualizations(output_dir, method_name, probe_images, nir_refs, records):
    vis_dir = os.path.join(output_dir, 'visualizations', method_name)
    os.makedirs(vis_dir, exist_ok=True)
    for idx, (probe, nir, rec) in enumerate(zip(probe_images, nir_refs, records)):
        if nir.shape[:2] != probe.shape[:2]:
            nir = resize_to_match(nir, probe.shape[:2])
        pred_mask = (rec['pred_mask'] * 255).astype(np.uint8)
        ref_mask = (rec['ref_mask'] * 255).astype(np.uint8)
        pred_sal = np.clip(rec['pred_saliency'] * 255.0, 0, 255).astype(np.uint8)
        ref_sal = np.clip(rec['ref_saliency'] * 255.0, 0, 255).astype(np.uint8)

        panel = np.concatenate([
            cv2.cvtColor(probe, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(nir, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(cv2.applyColorMap(pred_sal, cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(cv2.applyColorMap(ref_sal, cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(np.stack([pred_mask] * 3, axis=-1), cv2.COLOR_RGB2BGR),
            cv2.cvtColor(np.stack([ref_mask] * 3, axis=-1), cv2.COLOR_RGB2BGR),
        ], axis=1)
        cv2.imwrite(os.path.join(vis_dir, f'{idx:04d}_panel.png'), panel)


def format_table_row(method, result):
    sal = result['saliency']
    match = result['matching']
    top1 = round(match.get('top1', 0.0), 1)
    return {
        'Method': method,
        'Saliency F1 (%)': round(sal.get('f1_mean', 0.0) * 100.0, 1),
        'Saliency IoU (%)': round(sal.get('iou_mean', 0.0) * 100.0, 1),
        'VCI': round(sal.get('vci_mean', 0.0), 3),
        'Proxy Match Acc (%)': top1,
        'Top-1 Acc (%)': top1,
        'Top-5 Acc (%)': round(match.get('top5', 0.0), 1),
    }


def write_table4(output_dir, rows):
    header = ['Method', 'Saliency F1 (%)', 'Saliency IoU (%)', 'VCI',
              'Proxy Match Acc (%)', 'Top-5 Acc (%)']
    lines = ['\t'.join(header)]
    for row in rows:
        lines.append('\t'.join(str(row[h]) for h in header))

    txt_path = os.path.join(output_dir, 'table4_downstream.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    tex_path = os.path.join(output_dir, 'table4_downstream.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\\begin{tabular}{lccccc}\n\\hline\n')
        f.write('Method & F1 (\\%) & IoU (\\%) & VCI & Proxy Match (\\%) & Top-5 (\\%) \\\\ \\hline\n')
        for row in rows:
            f.write(f"{row['Method']} & {row['Saliency F1 (%)']} & {row['Saliency IoU (%)']} & "
                    f"{row['VCI']} & {row['Proxy Match Acc (%)']} & {row['Top-5 Acc (%)']} \\\\ \n")
        f.write('\\hline\n\\end{tabular}\n')

    return txt_path, tex_path


def _pick_method_row(rows, keyword, exclude=()):
    for row in rows:
        if keyword in row['Method'] and not any(x in row['Method'] for x in exclude):
            return row
    raise KeyError(f'No table row matched keyword={keyword!r}')


def write_paper_snippets(output_dir, rows):
    ours = _pick_method_row(rows, 'Ours')
    rgb = _pick_method_row(rows, 'RGB')
    pix = _pick_method_row(rows, 'Pix2Pix', exclude=('Ours',))

    proxy = lambda row: row['Proxy Match Acc (%)']

    snippet_en = (
        'We added a proxy downstream evaluation showing that generated images improve vein visibility '
        'on two practical tasks: vein-region saliency detection and 1:N identification against a '
        'gallery of NIR templates. Quantitatively, our method achieves '
        f"{proxy(ours)}% proxy matching accuracy, compared with "
        f"{proxy(rgb)}% for raw RGB input and "
        f"{proxy(pix)}% for vanilla Pix2Pix. "
        f"For saliency detection, our method reaches {ours['Saliency F1 (%)']}% F1 and "
        f"{ours['Saliency IoU (%)']}% IoU, versus "
        f"{rgb['Saliency F1 (%)']}%/{rgb['Saliency IoU (%)']}% (RGB) and "
        f"{pix['Saliency F1 (%)']}%/{pix['Saliency IoU (%)']}% (vanilla Pix2Pix)."
    )
    snippet_zh = (
        '新增了一项代理下游任务评估，结果表明生成的图像在两项实际任务中改善了静脉可见性：'
        '静脉区域显著性检测，以及针对图库NIR模板的1:N识别。'
        f"定量结果显示，我们的方法达到了{proxy(ours)}%的代理匹配准确率，"
        f"而原始RGB输入为{proxy(rgb)}%，标准Pix2Pix为{proxy(pix)}%。"
        f"在静脉显著性检测方面，本文方法取得{ours['Saliency F1 (%)']}% F1与"
        f"{ours['Saliency IoU (%)']}% IoU，原始RGB为{rgb['Saliency F1 (%)']}%/"
        f"{rgb['Saliency IoU (%)']}%，标准Pix2Pix为{pix['Saliency F1 (%)']}%/"
        f"{pix['Saliency IoU (%)']}%。"
    )

    en_path = os.path.join(output_dir, 'paper_snippet_en.txt')
    zh_path = os.path.join(output_dir, 'paper_snippet_zh.txt')
    with open(en_path, 'w', encoding='utf-8') as f:
        f.write(snippet_en + '\n')
    with open(zh_path, 'w', encoding='utf-8') as f:
        f.write(snippet_zh + '\n')
    return en_path, zh_path


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    test_dataroot = resolve_test_dataroot(args)
    ab_paths = sorted(make_dataset(test_dataroot))
    if len(ab_paths) == 0:
        raise RuntimeError(f'No test AB images found in {test_dataroot}')

    rgb_images, nir_images, subject_ids = [], [], []
    ours_images, pix2pix_images = [], []
    missing_ours, missing_pix = [], []

    for ab_path in ab_paths:
        rgb, nir = split_aligned_ab(ab_path)
        sid = subject_id_from_name(ab_path, args.id_regex)

        ours_path = find_generated_image(args.ours_results, ab_path, args.fake_suffix)
        pix_path = find_generated_image(args.pix2pix_results, ab_path, args.fake_suffix)

        if ours_path is None:
            missing_ours.append(ab_path)
            continue
        if pix_path is None:
            missing_pix.append(ab_path)
            continue

        rgb_images.append(rgb)
        nir_images.append(nir)
        subject_ids.append(sid)
        ours_images.append(read_rgb_image(ours_path))
        pix2pix_images.append(read_rgb_image(pix_path))

    if missing_ours:
        print(f'Warning: {len(missing_ours)} samples missing in ours_results (skipped).')
    if missing_pix:
        print(f'Warning: {len(missing_pix)} samples missing in pix2pix_results (skipped).')
    if len(rgb_images) == 0:
        raise RuntimeError('No overlapping test samples across dataroot and result folders.')

    results = {
        'RGB input': evaluate_method('RGB input', rgb_images, nir_images, subject_ids),
        'Vanilla Pix2Pix': evaluate_method('Vanilla Pix2Pix', pix2pix_images, nir_images, subject_ids),
        'Ours (Gabor-Pix2Pix)': evaluate_method('Ours (Gabor-Pix2Pix)', ours_images, nir_images, subject_ids),
    }

    table_rows = [format_table_row(name, res) for name, res in results.items()]

    if args.save_vis:
        save_visualizations(args.output_dir, 'RGB input', rgb_images, nir_images, results['RGB input']['records'])
        save_visualizations(args.output_dir, 'Vanilla Pix2Pix', pix2pix_images, nir_images,
                            results['Vanilla Pix2Pix']['records'])
        save_visualizations(args.output_dir, 'Ours (Gabor-Pix2Pix)', ours_images, nir_images,
                            results['Ours (Gabor-Pix2Pix)']['records'])

    json_path = os.path.join(args.output_dir, 'downstream_metrics.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'num_samples': len(rgb_images),
            'table4': table_rows,
            'details': {
                k: {
                    'num_samples': v['num_samples'],
                    'saliency': v['saliency'],
                    'matching': v['matching'],
                }
                for k, v in results.items()
            },
        }, f, indent=2, ensure_ascii=False)

    txt_path, tex_path = write_table4(args.output_dir, table_rows)
    snippet_en_path, snippet_zh_path = write_paper_snippets(args.output_dir, table_rows)

    print('\n=== Table 4: Proxy Downstream Evaluation ===')
    for row in table_rows:
        print(row)
    print(f'\nTest dataroot: {test_dataroot}')
    print(f'Saved metrics: {json_path}')
    print(f'Saved table:   {txt_path}')
    print(f'Saved LaTeX:   {tex_path}')
    print(f'Saved snippet (EN): {snippet_en_path}')
    print(f'Saved snippet (ZH): {snippet_zh_path}')
    with open(snippet_zh_path, encoding='utf-8') as f:
        print('\n--- Paper snippet (ZH) ---')
        print(f.read().strip())


if __name__ == '__main__':
    main()
