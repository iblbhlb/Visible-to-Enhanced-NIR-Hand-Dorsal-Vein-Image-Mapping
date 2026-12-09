# Proxy downstream evaluation: vein saliency + 1:N NIR gallery matching.
# Prerequisite: run test.py separately for OURS and vanilla Pix2Pix checkpoints.
# Outputs Table 4, JSON metrics, and EN/ZH paper snippets under ./results/downstream_eval/

$ProjectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $ProjectRoot

$DatasetRoot = "D:\2026-06\pix\multi_map_chenqihang\打包\数据集\high_quality_AB_for_pix2pix\AB"

python scripts/eval_downstream/evaluate.py `
  --dataroot $DatasetRoot `
  --phase test `
  --ours_results "./results/mend/test_latest/images" `
  --pix2pix_results "./results/pix2pix_baseline/test_latest/images" `
  --output_dir "./results/downstream_eval" `
  --save_vis
