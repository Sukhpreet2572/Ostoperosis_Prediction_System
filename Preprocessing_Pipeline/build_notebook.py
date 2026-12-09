"""Build and execute Preprocessing_Results/preprocessing_notebook.ipynb (a reproducible walk-through; no training)."""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Preprocessing_Results' / 'preprocessing_notebook.ipynb'
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md('# Knee X-ray pilot: preprocessing walk-through\n'
       '**Project:** Robust and Uncertainty-Aware Osteoporosis Risk Classification from Knee X-rays with an AI Health Assistant\n\n'
       'Two-class pilot (Normal vs Osteoporosis, single-knee radiographs). This notebook reloads the outputs of '
       '`Preprocessing_Pipeline/run_preprocessing.py`, demonstrates the transform on one image, and shows the validation results.\n\n'
       '*No model is trained here. Source images are only read. The test set is locked and is not inspected beyond counts.*'),
    code("import sys, json\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'Preprocessing_Results' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT / 'Preprocessing_Pipeline'))\nimport pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
         "from IPython.display import Image as Show, display\nimport config as C, transform as TR\nR = C.RESULTS_DIR\nprint('results directory:', R)"),
    md('## 1. Pilot dataset'),
    code("man = pd.read_csv(R / 'pilot_dataset_manifest.csv')\nprint(len(man), 'distinct radiographs')\n"
         "display(man.class_label.value_counts().to_frame('images'))\n"
         "display(man[['image_id','original_filename','class_label','split_group_id','original_width','original_height','original_format','processing_status']].head())"),
    md('## 2. Image quality control\nFlags send an image to manual review; no image was excluded.'),
    code("q = pd.read_csv(R / 'image_quality_report.csv')\nprint('readable:', int(q.readable.sum()), '/', len(q), '| manual review:', int(q.manual_review_required.sum()))\n"
         "flags = q.qc_flags.dropna().str.split('; ').explode().str.replace(r':.*', '', regex=True).value_counts()\ndisplay(flags.to_frame('images'))\n"
         "display(q.groupby('label')[['crop_used','marker_candidates_in_crop']].agg({'crop_used':'mean','marker_candidates_in_crop':lambda s:(s>0).mean()}).round(3))"),
    md('## 3. The transform on one image\n`transform.preprocess_image` is the single function used for training images; '
       '`Preprocessing_Results/preprocessing.py` is its frozen standalone copy for inference.'),
    code("r = man.iloc[0]\narrays, meta = TR.preprocess_image(C.PROJECT_ROOT / r.cleaned_file_path.replace('\\\\', '/'))\n"
         "fig, ax = plt.subplots(1, 5, figsize=(14, 3.4))\n"
         "panels = [(meta['intermediate_gray'], 'grayscale'), (meta['intermediate_crop'], 'knee crop'), (arrays['knee_crop_raw'], 'resized + padded'),"
         " (arrays['knee_crop'], 'final (primary)'), (arrays['knee_crop_clahe'], 'CLAHE (comparison)')]\n"
         "for a, (img, t) in zip(ax, panels):\n    a.imshow(img, cmap='gray', vmin=0, vmax=255); a.set_title(f'{t}\\n{img.shape[1]}x{img.shape[0]}', fontsize=9); a.axis('off')\n"
         "plt.show()\nprint({k: meta[k] for k in ['crop_used','crop_method','joint_y_frac','crop_w','crop_h','crop_scale']})"),
    md('## 4. Preprocessing figures'),
    code("for f in ['preprocessing_visualization.png','original_vs_processed.png','image_resolution_comparison.png',"
         "'brightness_contrast_comparison.png','class_sample_grid.png']:\n    print(f); display(Show(filename=str(R / f), width=900))"),
    md('## 5. Leakage-safe splits\nGroup-aware stratified 70/15/15 split on `split_group_id` (seed 42). '
       'Group-level splitting does **not** establish patient-level independence (no patient identifiers).'),
    code("sp = pd.read_csv(R / 'train_validation_test_split.csv')\ndisplay(pd.crosstab(sp.assigned_split, sp['class'], margins=True))\n"
         "print('groups in more than one partition:', int((sp.groupby('split_group_id').assigned_split.nunique() > 1).sum()))\n"
         "display(Show(filename=str(R / 'dataset_split_distribution.png'), width=800))"),
    code("cv = pd.read_csv(R / 'cv_folds_development_pool.csv')\n"
         "display(cv.groupby(['repeat','fold','label']).size().unstack().head(5))\n"
         "print('development pool:', cv.record_id.nunique(), 'images; repeats:', cv.repeat.nunique(), '; folds:', cv.fold.nunique())"),
    md('## 6. Validation'),
    code("v = pd.read_csv(R / 'validation_results.csv')\nprint(v.status.value_counts().to_dict())\ndisplay(v)"),
    md('## 7. PyTorch loading check (no training)'),
    code("import torch, dataset_loader as DL\nds = DL.make_torch_dataset(R / 'train_validation_test_split.csv', 'train')\n"
         "xb, yb, ids = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))\nprint(xb.shape, xb.dtype, yb.tolist())"),
    md('## Status\nPreprocessing and validation are complete. **ResNet-50 training has not been started and awaits researcher approval.**'),
]
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
ExecutePreprocessor(timeout=600, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(OUT.parent)}})
nbf.write(nb, OUT)
print('notebook written and executed:', OUT)
