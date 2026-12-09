"""Builds and executes ResNet50_Results/training_notebook.ipynb.

The notebook documents the experiment and reproduces the analysis from saved artefacts. It does NOT retrain
(CPU training of all runs takes several hours; use training_script.py for that) and it does NOT open the test set
again: test results are read from the saved one-time evaluation."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

import common as K

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# ResNet-50 baseline experiments (Milestone 3)\n"
       "**Exploratory classification of dataset-labelled Normal and Osteoporosis knee radiographs.** "
       "Research pilot - not a clinically validated diagnostic system.\n\n"
       "This notebook reads the saved artefacts of `training_script.py`. Re-training is done with the script:\n"
       "```\npython training_script.py verify\npython training_script.py fixed E1 E2 E3 E4 E1u\n"
       "python training_script.py cv E1 E2 E3 E4 --repeats 0\npython analyze.py select\n"
       "python training_script.py test\npython analyze.py results\n```"),
    code("import json, sys\nfrom pathlib import Path\nimport pandas as pd, torch\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'ResNet50_Results' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT / 'ResNet50_Pipeline'))\nimport training_script as TS\n"
         "OUT = ROOT / 'ResNet50_Results'\npd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)"),
    md("## 1. Environment, data integrity and test-set lock"),
    code("env = json.loads((OUT / 'environment_and_verification.json').read_text())\n"
         "print({k: env['environment'][k] for k in ('cpu_name', 'ram_gb', 'torch', 'torchvision', 'python', 'cuda_available')})\n"
         "print('determinism check identical:', env['determinism_check']['identical'])\n"
         "print('test lock now:', TS.verify_test_lock())"),
    md("## 2. Configuration"),
    code("cfg = json.loads((OUT / 'model_configurations.json').read_text())\n"
         "print(json.dumps(cfg['shared_configuration'], indent=1)[:2500])\npd.DataFrame(cfg['experiments']).T"),
    md("## 3. Marker review and masking"),
    code("dec = pd.read_csv(OUT / 'marker_masking' / 'marker_review_decisions.csv')\n"
         "print(dec.groupby(['source', 'decision']).size())\n"
         "log = pd.read_csv(OUT / 'marker_masking' / 'masking_log.csv')\n"
         "log.assign(masked=log.n_markers_masked > 0).groupby('label').masked.agg(['sum', 'size', 'mean'])"),
    md("## 4. Training histories (fixed split)"),
    code("H = pd.read_csv(OUT / 'training_history.csv')\nH.groupby('experiment').agg(epochs=('epoch', 'max'), best_val_loss=('val_loss', 'min'))"),
    code("from IPython.display import Image, display\ndisplay(Image(str(OUT / 'training_curves.png'), width=900))"),
    md("## 5. Cross-validation (development images only, 5 folds, repeat 0)"),
    code("pd.read_csv(OUT / 'cv_run_completeness.csv').groupby('experiment').agg(folds=('completed', 'sum'), held_out=('n_held_out', 'sum'))"),
    code("S = pd.read_csv(OUT / 'cross_validation_summary.csv').set_index('experiment')\n"
         "S[[c for c in S.columns if c.endswith(('_mean', '_sd')) and c.split('_mean')[0].split('_sd')[0] in "
         "('roc_auc', 'pr_auc_osteoporosis', 'balanced_accuracy', 'recall_sensitivity_osteoporosis', 'specificity')]].round(3)"),
    code("pd.read_csv(OUT / 'fold_level_results.csv')[['experiment', 'fold', 'n', 'roc_auc', 'balanced_accuracy', "
         "'recall_sensitivity_osteoporosis', 'specificity']].round(3)"),
    code("display(Image(str(OUT / 'figures' / 'cv_comparison.png'), width=900))\ndisplay(Image(str(OUT / 'figures' / 'foldwise_performance.png'), width=800))"),
    code("# Paired comparisons: Nadeau-Bengio corrected t-test, Holm across the 4 comparisons per metric (exploratory)\n"
         "pd.read_csv(OUT / 'experiment_statistical_comparisons.csv').round(3)"),
    md("## 6. Reproducibility: E1 first pass vs rerun, and run-to-run vs configuration differences"),
    code("pd.read_csv(OUT / 'reproducibility_analysis.csv').round(4)"),
    code("pd.read_csv(OUT / 'run_to_run_vs_configuration.csv').round(4)"),
    md("## 7. Shortcut analyses\nRobustness to resolution changes is **not** evidence that clinically meaningful information is preserved."),
    code("R = pd.read_csv(OUT / 'resolution_sensitivity_results.csv')\n"
         "R[['evaluation', 'experiment', 'resolution_pct', 'class', 'n', 'mean_p_osteo', 'mean_delta_p_vs_100', "
         "'prediction_consistency_vs_100', 'roc_auc', 'sensitivity', 'specificity']].round(3)"),
    code("display(Image(str(OUT / 'figures' / 'resolution_sensitivity.png'), width=900))"),
    code("pd.read_csv(OUT / 'marker_masking_results.csv').drop(columns=['note']).round(3)"),
    md("## 8. Model selection (amended rule, development data only) - both rules and the disclosure"),
    code("rec = json.loads((OUT / 'final_model_selection_record.json').read_text())\n"
         "print('ORIGINAL RULE:', json.dumps(rec['original_rule'], indent=1))\nprint('AMENDED RULE:', json.dumps(rec['amended_rule']['criteria'], indent=1))\n"
         "print('DISCLOSURE:', rec['disclosure'])\n"
         "print({k: rec[k] for k in ('C1_performance_equivalent', 'C5_balanced', 'after_C3_masking_rule', 'after_C2_resolution_sensitivity', "
         "'selected_experiment', 'preregistered_rule_outcome_for_reference', 'written_at')})"),
    code("print((OUT / 'audit_report.txt').read_text())"),
    md("## 9. Locked test set - the single saved evaluation of the selected model (not re-run here)"),
    code("print(json.loads((OUT / 'test_evaluation_log.json').read_text()))\n"
         "T = pd.read_csv(OUT / 'final_test_results.csv').iloc[0]\n"
         "pd.DataFrame({m: [T[m], T[m + '_ci_low'], T[m + '_ci_high']] for m in ('roc_auc', 'pr_auc_osteoporosis', 'balanced_accuracy', "
         "'accuracy', 'recall_sensitivity_osteoporosis', 'specificity', 'precision_osteoporosis', 'f1_osteoporosis')}, "
         "index=['value', 'ci_low', 'ci_high']).T.round(3)"),
    code("display(Image(str(OUT / 'figures' / 'confusion_matrices.png'), width=800))\ndisplay(Image(str(OUT / 'figures' / 'roc_curves.png'), width=800))"),
    md("## 10. Loading the selected model (inference on the fixed validation set)"),
    code("ck = torch.load(OUT / 'best_model.pth', weights_only=False)\nm = TS.build_model(); m.load_state_dict(ck['model_state_dict'])\n"
         "exp = ck['metadata']['experiment']; print('selected experiment:', exp, '| best epoch:', ck['metadata']['best_epoch'])\n"
         "sp = TS.load_split(); va = sp[sp.assigned_split == 'validation']\n"
         "p = TS.predict(m, TS.load_images(va, TS.EXPERIMENTS[exp]['masked']))\n"
         "pd.Series(TS.metrics(va.y.values, p)).round(3)"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
ExecutePreprocessor(timeout=900, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(K.OUT)}})
nbf.write(nb, K.OUT / 'training_notebook.ipynb')
errs = [o for c in nb.cells if c.cell_type == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error']
print('notebook written; errors:', len(errs))
