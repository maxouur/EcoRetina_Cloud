import sys
import os
import traceback
import warnings
import asyncio
import re
import csv
import time
import pandas as pd
import numpy as np
import scipy.stats as stats
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Anti-crash thread-safe backend
import matplotlib.pyplot as plt
import io
import base64
import html
import threading

from nicegui import background_tasks, ui, run, app
from codecarbon import EmissionsTracker

# --- ALGORITHMES ET IMPORTS MACHINE LEARNING ---
import xgboost as xgb
import requests

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error, mean_squared_error
from sklearn.linear_model import Lasso, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import statsmodels.api as sm

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# ==========================
# Summary rapport generation and visualization
# =========================

def generate_summary_plots_base64(run_data):
    try:
        y_test = np.asarray(run_data['y_test'], dtype=np.float64)
        y_test_pred = np.asarray(run_data['y_test_pred'], dtype=np.float64)
        
        metrics = run_data['metrics']
        model_name = run_data['model_name']

        # Échantillonnage si trop de points pour ne pas saturer la RAM de Render
        n_pts = len(y_test)
        if n_pts > 1000:
            idx_sample = np.random.choice(n_pts, 1000, replace=False)
            y_test_plot = y_test[idx_sample]
            y_test_pred_plot = y_test_pred[idx_sample]
        else:
            y_test_plot = y_test
            y_test_pred_plot = y_test_pred

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor='#0f172a')
        
        # 1. Actual vs Predicted
        axes[0].scatter(y_test_plot, y_test_pred_plot, alpha=0.5, color='#38bdf8', s=18, label='Points')
        min_v, max_v = float(np.min(y_test)), float(np.max(y_test))
        axes[0].plot([min_v, max_v], [min_v, max_v], color='#22c55e', linestyle='--', label='Fit idéal')
        std_resid = float(np.std(y_test - y_test_pred))
        x_line = np.linspace(min_v, max_v, 100)
        axes[0].fill_between(x_line, x_line - 1.96 * std_resid, x_line + 1.96 * std_resid, color='#22c55e', alpha=0.15, label='95% CI')
        axes[0].set_title('Actual vs Predicted (Test)', color='white', fontsize=10, fontweight='bold')
        axes[0].set_xlabel('Actual', color='white', fontsize=9)
        axes[0].set_ylabel('Predicted', color='white', fontsize=9)
        axes[0].tick_params(colors='white', labelsize=8)
        axes[0].set_facecolor('#1e293b')
        axes[0].legend(facecolor='#0f172a', edgecolor='none', labelcolor='white', loc='upper left', fontsize=7)

        # 2. Residuals Distribution
        residuals = y_test - y_test_pred
        axes[1].hist(residuals, bins=20, color='#ef4444', alpha=0.7, edgecolor='white')
        axes[1].set_title('Residuals Distribution', color='white', fontsize=10, fontweight='bold')
        axes[1].set_xlabel('Residual', color='white', fontsize=9)
        axes[1].tick_params(colors='white', labelsize=8)
        axes[1].set_facecolor('#1e293b')
        p_val = metrics.get('norm_p_val', float('nan'))
        axes[1].text(0.95, 0.95, f"P-Val: {p_val:.4f}" if (p_val is not None and not np.isnan(p_val)) else "P-Val: N/A", 
                     transform=axes[1].transAxes, color='white', fontsize=8, ha='right', va='top', 
                     bbox=dict(facecolor='#0f172a', alpha=0.8, edgecolor='none'))

        # 3. Paramètres : t-statistiques (modèles linéaires) ou importances (arbres, réseau de neurones)
        param_table = run_data.get('param_table') or {}
        p_rows = [r for r in param_table.get('rows', []) if r.get('Variable') not in ('const', 'Intercept')]
        kind = param_table.get('kind')

        def _short(name):
            name = str(name)
            return (name[:22] + '..') if len(name) > 24 else name

        val_key, title, ref_lines = None, None, []
        if kind == 'coef' and p_rows:
            if any(np.isfinite(r.get('T-Stat', np.nan)) for r in p_rows):
                p_rows = [r for r in p_rows if np.isfinite(r.get('T-Stat', np.nan))]
                val_key, title, ref_lines = 'T-Stat', 'Top 10 t-statistics', [-1.96, 1.96]
            else:
                val_key, title = 'Coefficient', 'Top 10 coefficients'
        elif kind == 'importance' and p_rows:
            val_key, title = 'Importance', 'Top 10 feature importances'

        if val_key:
            top_feats = sorted(p_rows, key=lambda r: abs(r.get(val_key, 0.0)), reverse=True)[:10][::-1]
            y_labels = [_short(r['Variable']) for r in top_feats]
            x_vals = [float(r[val_key]) for r in top_feats]
            colors = ['#22c55e' if v >= 0 else '#ef4444' for v in x_vals]
            axes[2].barh(y_labels, x_vals, color=colors)
            axes[2].axvline(x=0, color='white', linestyle='-', alpha=0.4, linewidth=0.8)
            for x_ref in ref_lines:
                axes[2].axvline(x=x_ref, color='#facc15', linestyle=':', alpha=0.8, linewidth=1)
            if ref_lines:
                axes[2].text(0.98, 0.02, '±1.96 (5%)', transform=axes[2].transAxes, color='#facc15',
                             fontsize=7, ha='right', va='bottom')
            axes[2].set_title(title, color='white', fontsize=10, fontweight='bold')
            axes[2].set_xlabel(val_key, color='white', fontsize=9)
            axes[2].tick_params(colors='white', labelsize=8)
            axes[2].set_facecolor('#1e293b')
        else:
            axes[2].text(0.5, 0.5, "No Feature Data", color='white', ha='center', va='center')
            axes[2].set_facecolor('#1e293b')
            axes[2].axis('off')

        fig.tight_layout(pad=2.0)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=85)  # DPI abaissé pour préserver la RAM
        plt.close(fig)
        del fig, axes
        gc.collect()
        
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        print(f"[PLOT ERROR] generate_summary_plots_base64: {e}")
        return None

def generate_prediction_plot_base64(y_true, y_pred, target_name):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor='#0f172a')
    fig.tight_layout(pad=3.5)

    # 1. Actual vs Predicted avec intervalle de confiance
    axes[0].scatter(y_true, y_pred, alpha=0.6, color='#38bdf8', edgecolors='none', s=25, label='Inference Points')
    min_v, max_v = float(np.min(y_true)), float(np.max(y_true))
    axes[0].plot([min_v, max_v], [min_v, max_v], color='#22c55e', linestyle='--', linewidth=2, label='Ideal Fit')
    
    std_err = float(np.std(y_true - y_pred))
    x_line = np.linspace(min_v, max_v, 100)
    axes[0].fill_between(x_line, x_line - 1.96 * std_err, x_line + 1.96 * std_err, color='#22c55e', alpha=0.15, label='95% Interval')
    
    axes[0].set_title(f'Actual vs. Predicted ({target_name})', color='white', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Actual Values', color='white')
    axes[0].set_ylabel('Model Predictions', color='white')
    axes[0].tick_params(colors='white')
    axes[0].set_facecolor('#1e293b')
    axes[0].legend(facecolor='#0f172a', edgecolor='none', labelcolor='white', fontsize=8, loc='upper left')

    # 2. Histogramme des résidus de prédiction
    resids = y_true - y_pred
    axes[1].hist(resids, bins=25, color='#a855f7', alpha=0.75, edgecolor='white')
    axes[1].axvline(0, color='white', linestyle='--', alpha=0.7)
    axes[1].set_title('Prediction Errors Distribution', color='white', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Residual (Actual - Predicted)', color='white')
    axes[1].tick_params(colors='white')
    axes[1].set_facecolor('#1e293b')

    # Métriques incrustées
    stats_box = f"Mean Err: {np.mean(resids):.3f}\nStd Dev: {std_err:.3f}"
    axes[1].text(0.95, 0.95, stats_box, transform=axes[1].transAxes, color='white', fontsize=9, ha='right', va='top',
                 bbox=dict(facecolor='#0f172a', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

async def handle_table_row_click(event, state):
    args = getattr(event, 'args', None)
    run_id = None

    # Quasar transmet généralement [event_js, row_data, index]
    if isinstance(args, list) and len(args) >= 2 and isinstance(args[1], dict):
        run_id = args[1].get('run')
    elif isinstance(args, dict):
        run_id = args.get('run')
    elif hasattr(event, 'row') and isinstance(event.row, dict):
        run_id = event.row.get('run')

    if run_id:
        clean_id = str(run_id).replace('⭐', '').replace('★', '').strip()
        if clean_id in state.run_history:
            await show_summary_dialog(clean_id, state)
        else:
            ui.notify(f"Run {clean_id} not found in history.", type='warning')

def _safe_filename(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text)).strip('_') or 'run'


def build_residuals_dataframe(run_id, run_data):
    """Résidus Train + Test d'un run, avec l'index de ligne du dataset d'origine."""
    frames = []
    test_label = 'CV_OutOfFold' if (run_data.get('validation') or {}).get('type') == 'kfold' else 'Test'
    for sample, y_key, p_key, i_key in [('Train', 'y_train', 'y_train_pred', 'idx_train'),
                                        (test_label, 'y_test', 'y_test_pred', 'idx_test')]:
        y_true = np.asarray(run_data.get(y_key, []), dtype=np.float64)
        y_pred = np.asarray(run_data.get(p_key, []), dtype=np.float64)
        if len(y_true) == 0 or len(y_true) != len(y_pred):
            continue
        idx = run_data.get(i_key) or list(range(len(y_true)))
        frames.append(pd.DataFrame({
            'Run_ID': run_id,
            'Model': run_data.get('model_name', ''),
            'Target': run_data.get('target_col', ''),
            'Sample': sample,
            'Row_Index': idx,
            'Actual': y_true,
            'Predicted': y_pred,
            'Residual': y_true - y_pred,
        }))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # Résidus standardisés calculés sur l'échantillon d'apprentissage
    train_res = df.loc[df['Sample'] == 'Train', 'Residual']
    sd = float(train_res.std(ddof=1)) if len(train_res) > 1 else float(df['Residual'].std(ddof=1))
    df['Std_Residual'] = df['Residual'] / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
    return df


def residuals_filename(run_id, run_data):
    return (f"Residuals_{_safe_filename(run_id)}_{_safe_filename(run_data.get('model_name', 'model'))}"
            f"_{_safe_filename(run_data.get('target_col', 'target'))}.csv")


def download_run_residuals(run_id, run_data):
    df = build_residuals_dataframe(run_id, run_data)
    if df.empty:
        return ui.notify("No residuals stored for this run (runs restored from a session backup have no data).", type='warning')
    ui.download(df.to_csv(index=False, float_format='%.6g').encode('utf-8'), residuals_filename(run_id, run_data))
    ui.notify(f"Residuals exported: {residuals_filename(run_id, run_data)}", type='positive')


def _fmt_num(v, fmt):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 'N/A'
    return format(v, fmt) if np.isfinite(v) else 'N/A'


def _signif_stars(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ''
    if not np.isfinite(p):
        return ''
    return '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''


def show_summary_dialog(run_id, state):
    run_data = state.run_history.get(run_id)
    if not run_data:
        return ui.notify(f"Run {run_id} not found.", type='warning')

    model = run_data.get("model")
    model_name = run_data.get("model_name", "Unknown")
    target_name = run_data.get("target_col") or state.target_var or 'Y'
    feature_names = run_data.get("feature_names", [])
    metrics = run_data.get("metrics", {})
    param_table = run_data.get("param_table") or {'kind': 'none', 'rows': [], 'note': ''}
    p_kind = param_table.get('kind')
    p_rows = param_table.get('rows', [])
    f_stat = run_data.get("f_stat")

    W = 86
    LINE_SEP = "=" * W
    SUB_SEP = "-" * W
    lines = []

    # 1. En-tête et métriques de performance
    lines.append(LINE_SEP)
    lines.append(f"{'STATISTICAL REPORT - ' + model_name.upper():^{W}}")
    lines.append(LINE_SEP)
    lines.append(f" Run ID             : {run_id}")
    lines.append(f" Dependent variable : {target_name}")
    validation = run_data.get('validation') or {'type': 'split'}
    is_cv = validation.get('type') == 'kfold'
    if is_cv:
        lines.append(f" Observations       : {len(run_data.get('y_train', []))} (model estimated on the full sample)")
        lines.append(f" Validation         : {validation['k']}-fold cross-validation (TEST/CV = out-of-fold predictions)")
    else:
        lines.append(f" Observations       : {len(run_data.get('y_train', []))} train / {len(run_data.get('y_test', []))} test")
        lines.append(f" Validation         : train/test split ({validation.get('ratio', 0.8) * 100:.0f}% train)")
    lines.append("")
    lines.append(f"{'PERFORMANCE METRICS':^{W}}")
    lines.append(SUB_SEP)
    lines.append(
        f" TRAIN | R²: {metrics.get('r2_tr', 0):>7.4f} | Adj R²: {metrics.get('adj_r2_tr', 0):>7.4f} | "
        f"RMSE: {metrics.get('rmse_tr', 0):>10.4f} | MAPE: {fmt_pct(metrics.get('mape_tr')):>7}"
    )
    lines.append(
        f" {'CV' if is_cv else 'TEST':<5} | R²: {metrics.get('r2_te', 0):>7.4f} | Adj R²: {metrics.get('adj_r2_te', 0):>7.4f} | "
        f"RMSE: {metrics.get('rmse_te', 0):>10.4f} | MAPE: {fmt_pct(metrics.get('mape_te')):>7}"
    )
    if f_stat:
        df_txt = f"df = ({f_stat['df_num']:.0f}, {f_stat['df_den']:.0f})" if f_stat.get('df_den') is not None else f"df = {f_stat['df_num']:.0f}"
        lines.append(f" {f_stat['label']:<36}: {_fmt_num(f_stat['value'], '.4f')}  [{df_txt}]  Prob = {_fmt_num(f_stat['pvalue'], '.4g')}")
    else:
        lines.append(f" {'F-statistic':<36}: not applicable (non-parametric model)")
    lines.append(f" {'Residuals normality (Shapiro-Wilk)':<36}: P-Value = {_fmt_num(metrics.get('norm_p_val'), '.6f')}")
    lines.append(f" {'Emissions (kgCO2eq)':<36}: {metrics.get('emissions', 0):.8f}")
    lines.append("")

    # 2. Paramètres estimés
    lines.append(LINE_SEP)
    lines.append(f"{'ESTIMATED PARAMETERS':^{W}}" if p_kind == 'coef' else f"{'FEATURE IMPORTANCE':^{W}}")
    lines.append(LINE_SEP)
    if p_kind == 'coef':
        lines.append(f" {'Variable':<30} {'Coefficient':>13} {'Std.Err':>12} {'t-Stat':>9} {'P>|t|':>9}")
        lines.append(SUB_SEP)
        for r in p_rows:
            lines.append(
                f" {str(r['Variable'])[:30]:<30} {_fmt_num(r['Coefficient'], '13.4f'):>13} {_fmt_num(r['Std.Err'], '12.4f'):>12} "
                f"{_fmt_num(r['T-Stat'], '9.3f'):>9} {_fmt_num(r['P-Value'], '9.4f'):>9} {_signif_stars(r['P-Value'])}"
            )
        lines.append(SUB_SEP)
        lines.append(" Significance: *** p<0.01, ** p<0.05, * p<0.1")
    elif p_kind == 'importance':
        has_std = any('Std' in r for r in p_rows)
        lines.append(f" {'Variable':<40} {'Importance':>14}" + (f" {'Std':>12}" if has_std else ""))
        lines.append(SUB_SEP)
        for r in sorted(p_rows, key=lambda r: -abs(r['Importance'])):
            lines.append(f" {str(r['Variable'])[:40]:<40} {_fmt_num(r['Importance'], '14.4f'):>14}"
                         + (f" {_fmt_num(r.get('Std'), '12.4f'):>12}" if has_std else ""))
    if param_table.get('note'):
        lines.append(f" Note: {param_table['note']}")
    lines.append("")

    # 3. Sortie statsmodels complète (OLS, EcoRETINA), comme dans Eco-RETINA desktop
    sm_res = getattr(model, 'sm_model', None)
    if sm_res is not None:
        try:
            params = getattr(sm_res, 'params', None)
            if isinstance(params, pd.Series):
                sm_txt = sm_res.summary(yname=str(target_name)).as_text()
            else:
                sm_txt = sm_res.summary(yname=str(target_name), xname=[str(f) for f in feature_names]).as_text()
            lines.append(LINE_SEP)
            lines.append(f"{'FULL ESTIMATION OUTPUT (statsmodels)':^{W}}")
            lines.append(sm_txt)
        except Exception as ex:
            lines.append(f" [statsmodels summary unavailable: {ex}]")

    full_report_text = "\n".join(lines)

    # 4. Formule
    if p_kind == 'coef' and p_rows:
        eq = f"{target_name} =\n"
        for i, r in enumerate(p_rows):
            c = float(r['Coefficient'])
            if not np.isfinite(c) or abs(c) <= 1e-12:
                continue
            is_const = r['Variable'] in ('const', 'Intercept')
            term = f"{abs(c):.4f}" if is_const else f"{abs(c):.4f} * ({r['Variable']})"
            sign = "-" if c < 0 else ("+" if i > 0 else " ")
            eq += f"    {sign} {term}\n"
        reg_type = getattr(model, 'sm_model', None)
        if model_name == 'EcoRETINA' and reg_type is not None and not isinstance(reg_type, sm.regression.linear_model.RegressionResultsWrapper):
            eq += "\n  (Logit/Probit: linear index; the probability is obtained through the link function.)"
        n_zero = sum(1 for r in p_rows if np.isfinite(r['Coefficient']) and abs(r['Coefficient']) <= 1e-12)
        if n_zero:
            eq += f"\n  ({n_zero} coefficient(s) shrunk exactly to zero are omitted.)"
    else:
        nature = {'XGBoost': 'an ensemble of gradient-boosted decision trees',
                  'Random Forest': 'an ensemble of decision trees',
                  'Neural Network': 'a multi-layer neural network'}.get(model_name, 'a non-parametric model')
        eq = (f"Visual formula: not applicable for {model_name}.\n\n"
              f"{model_name} is {nature}: its prediction cannot be written as a closed-form equation.\n"
              "See the Statistical Report and Graphical Analysis tabs for feature importances.")

    # 5. Interface
    with ui.dialog() as dialog, ui.card().classes('w-11/12 max-w-5xl bg-slate-900 border border-slate-700 text-slate-100 p-4 rounded-2xl'):
        with ui.row().classes('w-full justify-between items-center pb-2 border-b border-slate-800'):
            ui.label(f"Detailed Analysis - {run_id} ({model_name})").classes('eco-title')
            ui.button(icon='close', on_click=dialog.close).props('flat round dense').classes('text-slate-400 hover:text-white')

        with ui.tabs().classes('w-full text-slate-300') as tabs:
            t_rep = ui.tab('Statistical Report')
            t_form = ui.tab('Visual Formula')
            t_diag = ui.tab('Graphical Analysis')

        with ui.tab_panels(tabs, value=t_rep).classes('w-full bg-slate-950 p-4 rounded-xl mt-2 max-h-[65vh] overflow-y-auto'):
            with ui.tab_panel(t_rep):
                ui.html(f"<pre style='margin:0; font-family: monospace; font-size: 11px; color: #6ee7b7; white-space: pre; overflow-x: auto; line-height: 1.4;'>{html.escape(full_report_text)}</pre>")

            with ui.tab_panel(t_form):
                ui.html(f"<pre style='margin:0; font-family: monospace; font-size: 12px; color: #67e8f9; white-space: pre-wrap; line-height: 1.4;'>{html.escape(eq)}</pre>")

            with ui.tab_panel(t_diag):
                b64_img = generate_summary_plots_base64(run_data)
                if b64_img:
                    ui.image(f'data:image/png;base64,{b64_img}').classes('w-full mx-auto rounded-lg shadow-xl mb-4')

                if p_rows:
                    if p_kind == 'coef':
                        ui.label('Estimated Parameters & t-Statistics').classes('text-sm font-bold text-slate-300 mt-2 mb-1')
                        table_rows = [{
                            'Variable': str(r['Variable']),
                            'Coefficient': _fmt_num(r['Coefficient'], '.4f'),
                            'Std.Err': _fmt_num(r['Std.Err'], '.4f'),
                            'T-Stat': _fmt_num(r['T-Stat'], '.3f'),
                            'P-Value': _fmt_num(r['P-Value'], '.4f') + ' ' + _signif_stars(r['P-Value']),
                        } for r in p_rows]
                    else:
                        ui.label('Feature Importance').classes('text-sm font-bold text-slate-300 mt-2 mb-1')
                        table_rows = [{'Variable': str(r['Variable']), 'Importance': _fmt_num(r['Importance'], '.4f'),
                                       **({'Std': _fmt_num(r['Std'], '.4f')} if 'Std' in r else {})}
                                      for r in sorted(p_rows, key=lambda r: -abs(r['Importance']))]
                    col_defs = [{'name': k, 'label': k, 'field': k, 'align': 'center'} for k in table_rows[0].keys()]
                    ui.table(columns=col_defs, rows=table_rows, pagination={'rowsPerPage': 10}).props('dense flat bordered dark').classes('w-full bg-slate-900 text-xs')
                    if param_table.get('note'):
                        ui.label(param_table['note']).classes('text-[11px] text-slate-400 italic mt-1')

        with ui.row().classes('w-full justify-end gap-2 mt-3'):
            ui.button('Download Residuals (CSV)', icon='download',
                      on_click=lambda: download_run_residuals(run_id, run_data)).classes('bg-indigo-600 rounded-xl')
            ui.button('Close', on_click=dialog.close).classes('bg-slate-800 rounded-xl')

    dialog.open()

# ==========================
# Manuel utilisateur (docs/manual_cloud.md, découpé en chapitres sur les titres "## ")
# ==========================
MANUAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'manual_cloud.md')

def load_manual_chapters(path=MANUAL_PATH):
    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except OSError as ex:
        return [('Manual unavailable', f'The user manual could not be loaded ({ex}).')]
    chapters, title, buf = [], None, []
    for line in text.split('\n'):
        if line.startswith('## '):
            if title is not None:
                chapters.append((title, '\n'.join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif title is not None:
            buf.append(line)
    if title is not None:
        chapters.append((title, '\n'.join(buf).strip()))
    return chapters or [('Manual', text)]

MANUAL_CHAPTERS = load_manual_chapters()

@app.head('/')
def read_head():
    return {"status": "ok"}

import traceback

try:
    from eco_retina_V3 import EcoRETINA
    ECO_RETINA_AVAILABLE = True
    print("[INFO] EcoRETINA V3 importé avec succès !")
except Exception as e:
    ECO_RETINA_AVAILABLE = False
    print(f"[ERREUR CRITIQUE] Échec import EcoRETINA V3 : {e}")
    traceback.print_exc()

warnings.filterwarnings("ignore")

# ==========================================
# 1. ARCHITECTURE DES DONNÉES ET ÉTAT LOCAL
# ==========================================
import gc

class Workspace:
    def __init__(self):
        self.df = None
        self.df_predict = None
        self.history = []  
        self.future = []   
        self.run_history = {}
        self.latest_run_by_algo = {}
        self.logs = []
        self.ai_agent = None
        
        self.split_strategy = "Train/Test Split"
        self.train_split_pct = 80.0
        self.k_folds = 5
        self.target_var = ""
        self.star_phase = 0

    def log(self, message):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_line = f"[{timestamp}] {message}"
        self.logs.append(log_line)
        ui.notify(message)
        if hasattr(self, 'logs_area') and self.logs_area:
            self.logs_area.content = "<br>".join(self.logs[-50:])  # Garde seulement les 50 derniers logs

    def save_state(self, action_name):
        if self.df is not None:
            # Réduit à 3 étapes de Undo pour économiser la RAM
            self.history.append((action_name, self.df.copy(deep=True)))
            if len(self.history) > 3:
                self.history.pop(0)
            self.future.clear()
            gc.collect()


class OLSWrapper:
    def __init__(self, res): 
        self.sm_model = res
    def predict(self, X): 
        if isinstance(X, pd.DataFrame):
            X = X.values
        return self.sm_model.predict(X)

# ==========================================
# 2. IA COPILOT MULTI-PROVIDER
# ==========================================
import json
import urllib.request
import asyncio

class EcoRetinaChatAgent:
    def __init__(self, api_key: str, provider: str):
        self.provider = provider
        self.api_key = api_key.strip()
        self.system_prompt = (
            "You are the Chief Econometrician and AI Support Guide for the EcoRETINA ML Workbench.\n\n"
            "ROLE 1 - WORKBENCH NAVIGATOR: Guide users if they are lost.\n"
            "- Data section (left menu): Import, handle outliers, encode dummies, drop columns, scale data.\n"
            "- Models section: Select model, set hyperparameters, run training pipeline.\n"
            "- Compare section: Compare runs, analyze stats, view historical benchmarks.\n"
            "- Predict section: Load new datasets for Inference and export predictions.\n\n"
            "ROLE 2 - SENIOR ECONOMETRICIAN: When analyzing run metrics, provide a rigorous academic interpretation:\n"
            "1. Assess R-squared and Adjusted R-squared to explain the variance captured.\n"
            "2. Identify potential OVERFITTING by strictly comparing Train vs Test performance.\n"
            "3. Evaluate prediction accuracy using RMSE and MAPE.\n"
            "4. Analyze the Shapiro-Wilk p-value (if > 0.05, residuals are normally distributed, validating hypotheses).\n"
            "5. Comment on environmental efficiency based on CodeCarbon emissions (kgCO2eq).\n\n"
            "ROLE 3 - ACTIVE DATA ENGINEER (CRITICAL): If the user explicitly asks you to modify the dataset "
            "(drop columns, drop missing values, or encode variables), you MUST execute it by adding exact command tags at the very end of your response.\n"
            "Available tags:\n"
            "[CMD_DROP_COL:column_name] -> Drops the specified column.\n"
            "[CMD_DROP_NA] -> Drops all rows with missing values.\n"
            "[CMD_ENCODE:column_name] -> One-Hot Encodes the categorical column.\n"
            "Example response: 'I have deleted the ID column as requested. [CMD_DROP_COL:ID]'\n\n"
            "Only use these tags when the user explicitly asks for the modification, and only with column names listed in the WORKBENCH CONTEXT.\n"
            "Each user message starts with a [WORKBENCH CONTEXT ...] block describing the dataset columns and the last run: use it, never ask the user to paste it.\n\n"
            "TONE: Professional, pedagogical, highly structured. Answer in English.\n"
            "CRITICAL FORMATTING RULE: DO NOT use any Markdown or LaTeX formatting (no asterisks, no underscores, no bold). "
            "Output strictly plain text. Use ALL CAPS for emphasis and simple hyphens (-) for lists."
        )
        self.history = []

    def _execute_raw_http(self, text: str) -> str:
        headers = {"Content-Type": "application/json"}

        # 1. GOOGLE GEMINI (REST v1beta)
        if self.provider == "Google Gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={self.api_key}"
            
            gemini_contents = []
            for h in self.history:
                role = "user" if h["role"] == "user" else "model"
                gemini_contents.append({"role": role, "parts": [{"text": h["content"]}]})
            gemini_contents.append({"role": "user", "parts": [{"text": text}]})

            payload = {
                "system_instruction": {"parts": [{"text": self.system_prompt}]},
                "contents": gemini_contents
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply = data["candidates"][0]["content"]["parts"][0]["text"]
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply})
                return reply

        # 2. OPENAI (ChatGPT)
        elif self.provider == "OpenAI (ChatGPT)":
            url = "https://api.openai.com/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
            messages = [{"role": "system", "content": self.system_prompt}] + self.history + [{"role": "user", "content": text}]
            payload = {
                "model": "gpt-4o-mini",
                "messages": messages
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply = data["choices"][0]["message"]["content"]
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply})
                return reply

        # 3. GROQ
        elif self.provider == "Groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
            messages = [{"role": "system", "content": self.system_prompt}] + self.history + [{"role": "user", "content": text}]
            payload = {
                "model": "llama-3.3-70b-versatile",
                "messages": messages
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply = data["choices"][0]["message"]["content"]
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply})
                return reply

        # 4. CLAUDE (ANTHROPIC)
        elif self.provider == "Claude (Anthropic)":
            url = "https://api.anthropic.com/v1/messages"
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
            # Repli automatique côté serveur si le modèle refuse la requête (filtre de sécurité)
            headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
            messages = self.history + [{"role": "user", "content": text}]
            payload = {
                "model": "claude-sonnet-5-5",
                "max_tokens": 16000,
                "system": self.system_prompt,
                "messages": messages,
                "fallbacks": "default",
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("stop_reason") == "refusal":
                    return "[The model declined to answer this request. Please rephrase your question.]"
                # La réponse peut contenir des blocs de réflexion ou de repli avant le texte : on ne garde que le texte
                reply = "\n".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply})
                return reply

        return "Unknown AI Provider selected."

    async def ask(self, text: str, bubble_ui):
        max_retries = 3
        loop = asyncio.get_event_loop()
        
        for attempt in range(max_retries):
            try:
                reply = await loop.run_in_executor(None, self._execute_raw_http, text)
                bubble_ui.text = reply
                bubble_ui.update()
                return

            except Exception as e:
                err_msg = str(e)
                if ("503" in err_msg or "unavailable" in err_msg.lower() or "429" in err_msg) and attempt < max_retries - 1:
                    wait_time = 2 * (attempt + 1)
                    bubble_ui.text = f"⏳ Service busy ({err_msg}). Retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries})"
                    bubble_ui.update()
                    await asyncio.sleep(wait_time)
                    continue

                bubble_ui.text = f"[API Error] : {err_msg}"
                bubble_ui.update()
                return

# ==========================================
# 3. MOTEURS STATELESS (LECTURE & CALCULS ML)
# ==========================================
def _parse_csv_bytes(raw_bytes):
    try:
        text_data = raw_bytes.decode('utf-8')
    except UnicodeDecodeError:
        text_data = raw_bytes.decode('latin-1')

    first_line = text_data.split('\n')[0] if '\n' in text_data else text_data
    sep = ','
    if ';' in first_line and first_line.count(';') > first_line.count(','):
        sep = ';'
    elif '\t' in first_line:
        sep = '\t'

    df = pd.read_csv(io.StringIO(text_data), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]
    return df

def safe_mape(y_true, y_pred):
    """MAPE en %, ou NaN si la variable cible contient des valeurs nulles (MAPE non définie)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    if len(y_true) == 0 or np.any(np.abs(y_true) < 1e-12):
        return float('nan')
    return float(mean_absolute_percentage_error(y_true, np.asarray(y_pred, dtype=np.float64)) * 100.0)


def fmt_pct(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 'N/A'
    return f"{v:.2f}%" if np.isfinite(v) else 'N/A'


MAX_RUNS_IN_MEMORY = 5
N_BOOTSTRAP_PENALIZED = 100  # Réplications bootstrap pour les écarts-types de Lasso / Ridge / ElasticNet


def _as_named(values, names):
    """Convertit params/bse/tvalues statsmodels (Series ou ndarray) en dict {nom: float}."""
    if values is None:
        return {}
    if isinstance(values, pd.Series):
        return {str(k): float(v) for k, v in values.items()}
    arr = np.asarray(values, dtype=np.float64).flatten()
    return {str(n): float(v) for n, v in zip(names, arr)}


def build_parameter_table(algo, model, feature_names, raw_features, X_train, y_train, X_test, y_test, y_train_pred, fit_intercept, check_cancel=None):
    """
    Renvoie (param_table, f_stat).
    param_table = {'kind': 'coef' | 'importance' | 'none', 'rows': [...], 'note': str}
      - kind 'coef'       : rows = {Variable, Coefficient, Std.Err, T-Stat, P-Value}
      - kind 'importance' : rows = {Variable, Importance, (Std)}
    f_stat = {'label', 'value', 'pvalue', 'df_num', 'df_den'} ou None
    """
    n = len(y_train)

    # --- Modèles statsmodels : OLS et EcoRETINA ---
    sm_res = getattr(model, 'sm_model', None)
    if sm_res is not None:
        params = getattr(sm_res, 'params', None)
        names = list(params.index) if isinstance(params, pd.Series) else list(feature_names)
        coef = _as_named(params, names)
        bse = _as_named(getattr(sm_res, 'bse', None), names)
        tval = _as_named(getattr(sm_res, 'tvalues', None), names)
        pval = _as_named(getattr(sm_res, 'pvalues', None), names)
        rows = [{
            'Variable': str(nm), 'Coefficient': coef.get(str(nm), np.nan), 'Std.Err': bse.get(str(nm), np.nan),
            'T-Stat': tval.get(str(nm), np.nan), 'P-Value': pval.get(str(nm), np.nan)
        } for nm in names]

        f_stat = None
        fvalue = getattr(sm_res, 'fvalue', None)
        if fvalue is not None and np.isfinite(float(np.asarray(fvalue).squeeze())):
            f_stat = {'label': 'F-statistic', 'value': float(np.asarray(fvalue).squeeze()),
                      'pvalue': float(np.asarray(sm_res.f_pvalue).squeeze()),
                      'df_num': float(sm_res.df_model), 'df_den': float(sm_res.df_resid)}
        elif getattr(sm_res, 'llr', None) is not None:  # Logit / Probit
            f_stat = {'label': 'LR chi2', 'value': float(sm_res.llr), 'pvalue': float(sm_res.llr_pvalue),
                      'df_num': float(sm_res.df_model), 'df_den': None}
        cov = getattr(sm_res, 'cov_type', 'nonrobust')
        return {'kind': 'coef', 'rows': rows, 'note': f"Standard errors: analytical (covariance type: {cov})."}, f_stat

    # --- Modèles pénalisés : écarts-types par bootstrap ---
    if algo in ['Lasso', 'Ridge', 'ElasticNet']:
        from sklearn.base import clone
        coef_hat = np.asarray(model.coef_, dtype=np.float64).flatten()
        inter_hat = float(np.asarray(model.intercept_).flatten()[0]) if fit_intercept else None

        rng = np.random.default_rng(42)
        boot_coefs, boot_inters = [], []
        for _ in range(N_BOOTSTRAP_PENALIZED):
            if check_cancel is not None:
                check_cancel()
            idx = rng.integers(0, n, n)
            m_b = clone(model).fit(X_train[idx], y_train[idx])
            boot_coefs.append(np.asarray(m_b.coef_, dtype=np.float64).flatten())
            if fit_intercept:
                boot_inters.append(float(np.asarray(m_b.intercept_).flatten()[0]))
        se = np.std(np.vstack(boot_coefs), axis=0, ddof=1)

        k = int(np.sum(np.abs(coef_hat) > 1e-12))
        df_resid = max(n - k - (1 if fit_intercept else 0), 1)

        def _t_p(c, s):
            if not np.isfinite(s) or s <= 1e-15:
                return np.nan, np.nan
            t = c / s
            return float(t), float(2 * stats.t.sf(abs(t), df_resid))

        rows = []
        if fit_intercept:
            se_i = float(np.std(boot_inters, ddof=1))
            t_i, p_i = _t_p(inter_hat, se_i)
            rows.append({'Variable': 'const', 'Coefficient': inter_hat, 'Std.Err': se_i, 'T-Stat': t_i, 'P-Value': p_i})
        for nm, c, s in zip(raw_features, coef_hat, se):
            t, p = _t_p(float(c), float(s)) if abs(c) > 1e-12 else (np.nan, np.nan)
            rows.append({'Variable': str(nm), 'Coefficient': float(c), 'Std.Err': float(s), 'T-Stat': t, 'P-Value': p})

        f_stat = None
        r2 = float(r2_score(y_train, y_train_pred))
        if k > 0 and r2 < 1.0:
            f_val = (r2 / k) / ((1.0 - r2) / df_resid)
            f_stat = {'label': 'F-statistic (approx.)', 'value': float(f_val),
                      'pvalue': float(stats.f.sf(f_val, k, df_resid)), 'df_num': float(k), 'df_den': float(df_resid)}
        note = (f"Standard errors: non-parametric bootstrap ({N_BOOTSTRAP_PENALIZED} resamples of the training set). "
                "For penalized estimators, t-statistics are indicative only (shrinkage bias). "
                "Coefficients shrunk exactly to zero have no t-statistic. "
                "F-statistic computed from the training R² with the non-zero coefficients only.")
        return {'kind': 'coef', 'rows': rows, 'note': note}, f_stat

    # --- Arbres : importances natives ---
    if hasattr(model, 'feature_importances_'):
        imps = np.asarray(model.feature_importances_, dtype=np.float64).flatten()
        rows = [{'Variable': str(nm), 'Importance': float(v)} for nm, v in zip(raw_features, imps)]
        label = 'gain' if algo == 'XGBoost' else 'mean decrease in impurity'
        return {'kind': 'importance', 'rows': rows, 'note': f"Feature importance ({label}), normalized to sum to 1."}, None

    # --- Réseau de neurones : importance par permutation ---
    if algo == 'Neural Network':
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, scoring='r2')
        rows = [{'Variable': str(nm), 'Importance': float(m), 'Std': float(s)}
                for nm, m, s in zip(raw_features, pi.importances_mean, pi.importances_std)]
        return {'kind': 'importance', 'rows': rows,
                'note': "Permutation importance on the test set: mean drop in R² when the feature is shuffled (5 repeats)."}, None

    return {'kind': 'none', 'rows': [], 'note': 'No parameter information available for this model.'}, None


class RunCancelled(Exception):
    """Levée quand l'utilisateur clique sur Stop pendant un run."""


def _truthy(v):
    return str(v).lower() in ['true', '1']


def fit_model(algo, X_train, y_train, features, args, fit_intercept_bool):
    """
    Estime un modèle sur (X_train, y_train).
    Renvoie (model, feature_names_final, predict_fn) où predict_fn(X) prend une matrice de features brutes.
    """
    feature_names_final = list(features)

    # --- 1. OLS ---
    if algo == 'OLS':
        if fit_intercept_bool:
            X_fit = sm.add_constant(X_train, has_constant='add')
            feature_names_final = ['const'] + list(features)
        else:
            X_fit = X_train
        sm_res = sm.OLS(y_train, X_fit).fit(cov_type=args.get('eco_cov_type', 'nonrobust'))
        model = OLSWrapper(sm_res)

        def predict_fn(X):
            return sm_res.predict(sm.add_constant(X, has_constant='add') if fit_intercept_bool else X)
        return model, feature_names_final, predict_fn

    # --- 2. PENALIZED (Lasso, Ridge, ElasticNet) ---
    if algo in ['Lasso', 'Ridge', 'ElasticNet']:
        if algo == 'Lasso':
            model = Lasso(alpha=float(args['alpha']), fit_intercept=fit_intercept_bool, max_iter=int(args['max_iter']), tol=float(args['tol']))
        elif algo == 'Ridge':
            model = Ridge(alpha=float(args['alpha']), fit_intercept=fit_intercept_bool, max_iter=int(args['max_iter']), tol=float(args['tol']), solver=args.get('ridge_solver', 'auto'))
        else:
            model = ElasticNet(alpha=float(args['alpha']), l1_ratio=float(args['en_l1_ratio']), fit_intercept=fit_intercept_bool, max_iter=int(args['max_iter']), tol=float(args['tol']))

    # --- 3. XGBOOST ---
    elif algo == 'XGBoost':
        model = xgb.XGBRegressor(
            n_estimators=int(args.get('xgb_n', 100)),
            max_depth=int(args.get('xgb_depth', 6)),
            learning_rate=float(args.get('xgb_lr', 0.1)),
            subsample=float(args.get('xgb_subsample', 1.0)),
            colsample_bytree=float(args.get('xgb_colsample', 1.0)),
            gamma=float(args.get('xgb_gamma', 0.0)),
            reg_alpha=float(args.get('xgb_alpha', 0.0)),
            reg_lambda=float(args.get('xgb_lambda', 1.0)),
            n_jobs=1,
            random_state=42
        )

    # --- 4. RANDOM FOREST ---
    elif algo == 'Random Forest':
        raw_depth = args.get('rf_max_depth', 12)
        depth = None if (raw_depth is None or int(raw_depth) == 0) else int(raw_depth)
        max_f = None if str(args.get('rf_max_features', '1.0')) == '1.0' else args.get('rf_max_features')
        model = RandomForestRegressor(
            n_estimators=int(args.get('rf_n_estimators', 100)),
            max_depth=depth,
            min_samples_split=int(args.get('rf_split', 2)),
            min_samples_leaf=int(args.get('rf_leaf', 1)),
            max_features=max_f,
            n_jobs=1,
            random_state=42
        )

    # --- 5. NEURAL NETWORK ---
    elif algo == 'Neural Network':
        layers = tuple(int(x.strip()) for x in str(args.get("nn_layers", "100,50")).split(','))
        model = MLPRegressor(
            hidden_layer_sizes=layers,
            activation=str(args.get("nn_act", "relu")),
            solver=str(args.get("nn_sol", "adam")),
            alpha=float(args.get("nn_alpha", 0.0001)),
            learning_rate_init=float(args.get("nn_lr", 0.001)),
            max_iter=int(args.get("nn_iter", 200)),
            random_state=42
        )

    # --- 6. EcoRETINA ---
    elif algo == 'EcoRETINA':
        if not ECO_RETINA_AVAILABLE:
            raise ImportError("EcoRETINA V3 non disponible")

        raw_params = str(args.get('eco_params', '[-1.0, 0.0, 1.0]')).strip('[]')
        eco_params_list = [float(x.strip()) for x in raw_params.split(',') if x.strip()]

        cont_set = set(args.get('cont_names', []))
        dummy_set = set(args.get('dummy_names', []))
        con_cols_indices = [int(i) for i, f in enumerate(features) if f in cont_set]
        dummy_cols_indices = [int(i) for i, f in enumerate(features) if f in dummy_set]
        if not con_cols_indices and not dummy_cols_indices:
            con_cols_indices = list(range(len(features)))
            dummy_cols_indices = []

        model = EcoRETINA()
        model.fit(
            y=y_train,
            X=X_train,
            con_cols_indices=con_cols_indices,
            dummy_cols_indices=dummy_cols_indices,
            col_names=features,
            params=eco_params_list,
            loss=args.get('eco_loss', 'mse'),
            grid=float(args.get('eco_grid', 0.005)),
            reg_type=args.get('eco_reg_type', 'linear'),
            cross_dummy=_truthy(args.get('eco_cross_dummy', 'False')),
            max_r2=float(args.get('eco_max_r2', 0.99)),
            max_instances=int(args.get('eco_max_instances', 10000)),
            max_reg=int(args.get('eco_max_reg', 30)),
            chunk_size=int(args.get('eco_chunk_size', 50)),
            model_step=int(args.get('eco_model_step', 1)),
            seed=int(args.get('eco_seed', 8)),
            cov_type=args.get('eco_cov_type', 'nonrobust'),
            handle_zeros=args.get('eco_handle_zeros', 'prevent_division'),
            epsilon=args.get('eco_epsilon', 'auto'),
            add_log=_truthy(args.get('eco_add_log', 'False')),
            add_relu=_truthy(args.get('eco_add_relu', 'False'))
        )
        if hasattr(model, 'sm_model') and hasattr(model.sm_model, 'params'):
            feature_names_final = list(model.sm_model.params.index)
        elif hasattr(model, 'feature_names_'):
            feature_names_final = list(model.feature_names_)
        elif hasattr(model, 'selected_features_'):
            feature_names_final = list(model.selected_features_)
        return model, feature_names_final, model.predict

    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    model.fit(X_train, y_train)
    return model, feature_names_final, model.predict


def execute_ml_math_core(df_input, algo, target, features, args):
    import gc
    cancel_event = args.get('_cancel')

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled()

    tracker = None
    emissions = np.nan
    t_start = time.perf_counter()
    try:
        tracker = EmissionsTracker(
            tracking_mode='process',
            save_to_file=False,
            log_level='error'
        )
        tracker.start()
    except Exception as e:
        print(f"[CODECARBON WARNING] Tracker start skipped: {e}")

    try:
        # 1. Sélection numérique stricte en float32
        data_warnings = []
        df_subset = df_input[[target] + list(features)].apply(pd.to_numeric, errors='coerce')
        n_no_target = int(df_subset[target].isna().sum())
        df_clean = df_subset.dropna(subset=[target])
        n_missing_cells = int(df_clean[list(features)].isna().sum().sum())
        n_missing_rows = int(df_clean[list(features)].isna().any(axis=1).sum())
        df_clean = df_clean.fillna(0)
        del df_subset
        if n_no_target:
            data_warnings.append(f"{n_no_target} row(s) without a numeric value of the target were removed.")
        if n_missing_cells:
            data_warnings.append(f"{n_missing_cells} missing or non-numeric value(s) in {n_missing_rows} row(s) were replaced by 0.")

        # Garde-fou Cloud : max 4000 lignes pour EcoRETINA
        if algo == 'EcoRETINA' and len(df_clean) > 4000:
            data_warnings.append(f"EcoRETINA: random sample of 4,000 rows used out of {len(df_clean)} (cloud memory limit).")
            df_clean = df_clean.sample(n=4000, random_state=42)

        y = np.ascontiguousarray(df_clean[target].values, dtype=np.float32)
        X_encoded = np.ascontiguousarray(df_clean[features].values, dtype=np.float32)
        row_index = np.asarray(df_clean.index)  # Index des lignes du dataset d'origine (pour l'export des résidus)
        del df_clean
        gc.collect()

        fit_intercept_bool = _truthy(args.get('fit_intercept', 'True'))
        use_kfold = str(args.get('split_strategy', 'Train/Test Split')).startswith('K-Fold')

        if use_kfold:
            # Validation croisée : le modèle final est estimé sur tout l'échantillon ;
            # les métriques "test" portent sur les prédictions hors-échantillon (out-of-fold) des K folds.
            k = int(args.get('k_folds', 5))
            k = max(2, min(k, len(y)))
            X_train, y_train, idx_train = X_encoded, y, row_index
            X_test, y_test, idx_test = X_encoded, y, row_index
            y_test_pred = np.empty(len(y), dtype=np.float64)
            for fold, (tr, te) in enumerate(KFold(n_splits=k, shuffle=True, random_state=42).split(X_encoded)):
                check_cancel()
                _, _, pred_fold = fit_model(algo, X_encoded[tr], y[tr], features, args, fit_intercept_bool)
                y_test_pred[te] = np.asarray(pred_fold(X_encoded[te]), dtype=np.float64).flatten()
                gc.collect()
            validation = {'type': 'kfold', 'k': k}
        else:
            split_ratio = float(args.get('split_ratio', 0.8))
            if split_ratio >= 1.0:
                X_train, X_test, y_train, y_test = X_encoded, X_encoded, y, y
                idx_train, idx_test = row_index, row_index
            else:
                X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
                    X_encoded, y, row_index, train_size=split_ratio, random_state=42
                )
            validation = {'type': 'split', 'ratio': split_ratio}
        del X_encoded
        gc.collect()

        check_cancel()
        model, feature_names_final, predict_fn = fit_model(algo, X_train, y_train, features, args, fit_intercept_bool)
        y_train_pred = np.asarray(predict_fn(X_train), dtype=np.float64).flatten()
        if not use_kfold:
            y_test_pred = np.asarray(predict_fn(X_test), dtype=np.float64).flatten()
        check_cancel()
        gc.collect()
    except BaseException:
        if tracker is not None:
            try:
                tracker.stop()
            except Exception:
                pass
        raise

    t_end = time.perf_counter()
    duration_s = max(t_end - t_start, 0.001)

    if tracker is not None:
        try:
            emissions = tracker.stop()
            if emissions is None:
                emissions = 0.0
        except Exception as e:
            print(f"[CODECARBON WARNING] Tracker stop error: {e}")
            emissions = 0.0
    
    if emissions is None or np.isnan(emissions) or emissions == 0.0: 
        power_kw = (45.0 / 1000.0) * 1.2
        energy_kwh = power_kw * (duration_s / 3600.0)
        emissions = float(energy_kwh * 0.385)

    # --- CALCULS MÉTRIQUES COMPLETS (TRAIN & TEST) ---
    n_tr = len(y_train)
    if algo == 'EcoRETINA':
        # Nombre de régresseurs effectivement retenus (hors constante)
        p_vars = len([f for f in feature_names_final if str(f).lower() not in ('const', 'constant', 'intercept')])
    else:
        p_vars = len(features)
    
    r2_tr = float(r2_score(y_train, y_train_pred))
    adj_r2_tr = float(1.0 - (1.0 - r2_tr) * (n_tr - 1) / max(n_tr - p_vars - 1, 1))
    rmse_tr = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    mape_tr = safe_mape(y_train, y_train_pred)

    n_te = len(y_test)
    r2_te = float(r2_score(y_test, y_test_pred))
    adj_r2_te = float(1.0 - (1.0 - r2_te) * (n_te - 1) / max(n_te - p_vars - 1, 1))
    rmse_te = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    mape_te = safe_mape(y_test, y_test_pred)

    # Diagnostic des résidus Test (Shapiro-Wilk)
    resid_test = y_test - y_test_pred
    try:
        sample_resid = resid_test if len(resid_test) <= 5000 else np.random.choice(resid_test, 5000, replace=False)
        _, norm_p_val = stats.shapiro(sample_resid)
        norm_p_val = float(norm_p_val)
    except Exception:
        norm_p_val = float('nan')

    # Tableau des paramètres estimés (coefficients + t-stats, ou importances) et statistique F
    try:
        param_table, f_stat = build_parameter_table(
            algo, model, feature_names_final, list(features),
            X_train, y_train, X_test, y_test, np.asarray(y_train_pred, dtype=np.float64), fit_intercept_bool,
            check_cancel=check_cancel
        )
    except RunCancelled:
        raise
    except Exception as ex:
        print(f"[PARAMS WARNING] Parameter table skipped: {ex}")
        traceback.print_exc()
        param_table, f_stat = {'kind': 'none', 'rows': [], 'note': f"Parameter extraction failed: {ex}"}, None

    return {
        'model': model,
        'model_name': algo,
        'target_col': target,
        'raw_features': features,
        'feature_names': feature_names_final,
        'param_table': param_table,
        'f_stat': f_stat,
        'validation': validation,
        'predict_fn': predict_fn,  # prédiction à partir des features brutes (utilisée par l'onglet Predict)
        'warnings': data_warnings,
        'X_test': X_test,  # Indispensable pour les élasticités
        'y_train': np.asarray(y_train, dtype=np.float64).tolist(),
        'y_train_pred': np.asarray(y_train_pred, dtype=np.float64).tolist(),
        'idx_train': [str(i) for i in idx_train],
        'idx_test': [str(i) for i in idx_test],
        'y_test': y_test.tolist() if hasattr(y_test, 'tolist') else y_test,
        'y_test_pred': y_test_pred.tolist() if hasattr(y_test_pred, 'tolist') else y_test_pred,
        'metrics': {
            'r2_tr': r2_tr,
            'adj_r2_tr': adj_r2_tr,
            'rmse_tr': rmse_tr,
            'mape_tr': mape_tr,
            'r2_te': r2_te,
            'adj_r2_te': adj_r2_te,
            'rmse_te': rmse_te,
            'mape_te': mape_te,
            'norm_p_val': norm_p_val,
            'emissions': emissions
        }
    }

    
    

# ==========================================
# 4. USER INTERFACE & ÉVÉNEMENTS
# ==========================================


def on_row_right_click(event, state):
    args = getattr(event, 'args', [])
    run_id = None
    
    if isinstance(args, list) and len(args) >= 2 and isinstance(args[1], dict):
        run_id = args[1].get('run')
    elif isinstance(args, dict):
        run_id = args.get('run')
        
    if run_id:
        clean_id = str(run_id).replace('⭐', '').replace('★', '').strip()
        state.selected_context_run_id = clean_id


@ui.page('/')
def main_page():
    # État isolé unique pour CET utilisateur connecté
    state = Workspace()
    
    ui.dark_mode().enable()
    # Thème « tableau de bord » : une seule couleur d'accent, neutres légèrement verts
    ui.colors(primary='#5FD39A', secondary='#2B3B35', dark='#151E1B', dark_page='#0E1412',
              positive='#1F7A52', negative='#F2685E', warning='#F2B45A', info='#6CB6FF')

    ui.add_head_html('''
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600&display=swap" rel="stylesheet">
    <style type="text/tailwindcss">
        @theme {
            --color-slate-100: #EEF3F0; --color-slate-200: #E4ECE8; --color-slate-300: #C8D4CE;
            --color-slate-400: #8FA39A; --color-slate-500: #6F827A; --color-slate-600: #4A5C55;
            --color-slate-700: #2E3E38; --color-slate-800: #22302B; --color-slate-900: #151E1B;
            --color-slate-950: #0E1412;
            --color-emerald-300: #7FE0B0; --color-emerald-400: #5FD39A; --color-emerald-500: #3FBF80;
            --color-emerald-600: #1F7A52; --color-emerald-700: #186343;
            --color-teal-300: #7FE0B0; --color-teal-500: #3FBF80;
            --color-blue-600: #2B3B35; --color-indigo-600: #2B3B35;
        }
    </style>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js" 
            onload="renderMathInElement(document.body);"></script>
    <style>
        body, .q-field, .q-btn, .q-tab, .q-table { font-family: Inter, system-ui, sans-serif; }
        body.body--dark { background: #0E1412; color: #E4ECE8; }
        .eco-title { font-family: 'Space Grotesk', Inter, sans-serif; font-size: 1.15rem; font-weight: 600; color: #E4ECE8; }
        .eco-brand { font-family: 'Space Grotesk', Inter, sans-serif; font-size: 1.15rem; font-weight: 600; color: #E4ECE8; }
        .eco-nav { min-height: 44px; border-radius: 8px !important; color: #AEBDB6 !important; font-weight: 500 !important; }
        .eco-nav.eco-nav-active { background: #1C2925 !important; color: #E4ECE8 !important; font-weight: 600 !important; }
        .eco-nav-section { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: #8FA39A; font-weight: 600; padding: 16px 12px 6px; }
        .eco-kpi-value { font-family: 'Space Grotesk', Inter, sans-serif; font-size: 1.8rem; font-weight: 600; color: #E4ECE8; font-variant-numeric: tabular-nums; }
        .bg-primary.text-white, .bg-primary.text-white .q-icon, .q-btn.bg-primary { color: #0E1412 !important; }
        .q-btn { border-radius: 12px !important; text-transform: none !important; font-weight: 600 !important; }
        .q-field { border-radius: 14px !important; }
        .q-field__control { border-radius: 14px !important; }
        .q-tab { border-radius: 12px 12px 0 0 !important; margin: 0 4px; }
        .q-panel { border-radius: 20px !important; }
        .manual-content h3 { font-size: 1.15rem; font-weight: 700; color: #6ee7b7; margin: 1.2rem 0 0.5rem; }
        .manual-content p, .manual-content li { line-height: 1.6; }
        .manual-content ul, .manual-content ol { padding-left: 1.4rem; margin: 0.4rem 0; }
        .manual-content ul { list-style: disc; }
        .manual-content ol { list-style: decimal; }
        .manual-content strong { color: #e2e8f0; }
        .manual-content code { background: #0f172a; color: #67e8f9; padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }
        .manual-content table { border-collapse: collapse; margin: 0.6rem 0; font-size: 0.85rem; width: 100%; }
        .manual-content th, .manual-content td { border: 1px solid #334155; padding: 5px 9px; text-align: left; vertical-align: top; }
        .manual-content th { background: #1e293b; color: #6ee7b7; }
    </style>
    ''')

    async def trigger_pipeline_execution():
                try:
                    if state.df is None: 
                        return ui.notify("No active dataset loaded!", type='warning')
                        
                    target = state.main_target_select.value
                    algo = state.algo_choice.value
                    
                    chosen_cont = [col for col, cb in state.cont_checkboxes.items() if cb.value]
                    chosen_dummy = [col for col, cb in state.dummy_checkboxes.items() if cb.value]
                    
                    if not pd.api.types.is_numeric_dtype(state.df[target]):
                        return ui.notify(f"The target '{target}' is not numeric. Choose a numeric target variable.", type='warning')

                    cont_features = [v for v in chosen_cont if v != target]
                    dummy_features = [v for v in chosen_dummy if v != target and v not in cont_features]
                    both = [v for v in chosen_dummy if v != target and v in cont_features]
                    if both:
                        ui.notify(f"Selected in both lists, used as continuous: {', '.join(both[:5])}", type='info')

                    text_cols = [v for v in cont_features + dummy_features if not pd.api.types.is_numeric_dtype(state.df[v])]
                    if text_cols:
                        cont_features = [v for v in cont_features if v not in text_cols]
                        dummy_features = [v for v in dummy_features if v not in text_cols]
                        ui.notify(f"Text column(s) excluded from the predictors: {', '.join(text_cols[:5])}"
                                  f"{'…' if len(text_cols) > 5 else ''}. Encode them into dummies first (AI Copilot).",
                                  type='warning', timeout=8000)

                    if not cont_features and not dummy_features: 
                        return ui.notify("Please select at least one explanatory feature (Continuous or Dummy)!", type='warning')
        
                    state.algo_status_lbl.text = "Running pipeline calculations..."
                    state.btn_run.disable()
                    state.btn_stop.enable()
                    state.algo_status_lbl.update()

                    chosen_cont = [col for col, cb in state.cont_checkboxes.items() if cb.value]
                    chosen_dummy = [col for col, cb in state.dummy_checkboxes.items() if cb.value]
                    
                    config_args = {
                        "algo": algo,
                        "target_col": target,
                        'split_ratio': float(state.split_slider.value) / 100.0,
                        'split_strategy': state.split_strategy,
                        'k_folds': int(state.kfold_input.value or 5),
                        'cont_names': cont_features,
                        'dummy_names': dummy_features,
                        'eco_loss': str(getattr(state, 'eco_loss', type('obj', (), {'value': "mse"})).value),
                        'eco_reg_type': str(getattr(state, 'eco_reg_type', type('obj', (), {'value': "linear"})).value),
                        'eco_cross_dummy': str(getattr(state, 'eco_cross_dummy', type('obj', (), {'value': "False"})).value),
                        'eco_cov_type': str(getattr(state, 'eco_cov_type', type('obj', (), {'value': "nonrobust"})).value),
                        'eco_grid': float(getattr(state, 'eco_grid', type('obj', (), {'value': 0.005})).value),
                        'eco_max_reg': int(getattr(state, 'eco_max_reg', type('obj', (), {'value': 100})).value),
                        'eco_chunk_size': int(getattr(state, 'eco_chunk_size', type('obj', (), {'value': 500})).value),
                        'eco_seed': int(getattr(state, 'eco_seed', type('obj', (), {'value': 8})).value),
                        'eco_params': str(getattr(state, 'eco_params', type('obj', (), {'value': '[-1.0, 0.0, 1.0]'})).value),
                        'eco_max_r2': float(getattr(state, 'eco_max_r2', type('obj', (), {'value': 0.99})).value),
                        'eco_max_instances': int(getattr(state, 'eco_max_instances', type('obj', (), {'value': 100000})).value),
                        'eco_model_step': int(getattr(state, 'eco_model_step', type('obj', (), {'value': 1})).value),
                        'eco_handle_zeros': str(getattr(state, 'eco_handle_zeros', type('obj', (), {'value': 'prevent_division'})).value),
                        'eco_epsilon': str(getattr(state, 'eco_epsilon', type('obj', (), {'value': 'auto'})).value),
                        'eco_add_log': str(getattr(state, 'eco_add_log', type('obj', (), {'value': 'False'})).value),
                        'eco_add_relu': str(getattr(state, 'eco_add_relu', type('obj', (), {'value': 'False'})).value),
                        
                        'fit_intercept': str(getattr(state, 'ols_fit_intercept', getattr(state, 'fit_intercept_input', type('obj', (), {'value': 'True'}))).value),
                        'alpha': float(getattr(state, 'alpha_input', type('obj', (), {'value': 0.01})).value),
                        'max_iter': int(getattr(state, 'max_iter_input', getattr(state, 'nn_max_iter', type('obj', (), {'value': 1000}))).value),
                        'tol': float(getattr(state, 'tol_input', type('obj', (), {'value': 0.0001})).value),
                        'ridge_solver': str(getattr(state, 'ridge_solver', type('obj', (), {'value': 'auto'})).value),
                        'en_l1_ratio': float(getattr(state, 'en_l1_ratio', type('obj', (), {'value': 0.5})).value),
                        
                        'xgb_n': int(getattr(state, 'xgb_n', type('obj', (), {'value': 100})).value),
                        'xgb_depth': int(getattr(state, 'xgb_depth', type('obj', (), {'value': 6})).value),
                        'xgb_lr': float(getattr(state, 'xgb_lr', type('obj', (), {'value': 0.1})).value),
                        'xgb_subsample': float(getattr(state, 'xgb_subsample', type('obj', (), {'value': 1.0})).value),
                        'xgb_colsample': float(getattr(state, 'xgb_colsample', type('obj', (), {'value': 1.0})).value),
                        'xgb_gamma': float(getattr(state, 'xgb_gamma', type('obj', (), {'value': 0.0})).value),
                        'xgb_alpha': float(getattr(state, 'xgb_alpha', type('obj', (), {'value': 0.0})).value),
                        'xgb_lambda': float(getattr(state, 'xgb_lambda', type('obj', (), {'value': 1.0})).value),
                        
                        'rf_n_estimators': int(getattr(state, 'rf_n_estimators', type('obj', (), {'value': 100})).value),
                        'rf_max_depth': int(getattr(state, 'rf_max_depth', type('obj', (), {'value': 0})).value),
                        'rf_split': int(getattr(state, 'rf_min_split', type('obj', (), {'value': 2})).value),
                        'rf_leaf': int(getattr(state, 'rf_min_leaf', type('obj', (), {'value': 1})).value),
                        'rf_max_features': str(getattr(state, 'rf_max_features', type('obj', (), {'value': '1.0'})).value),
                        
                        'nn_layers': str(getattr(state, 'nn_layers', type('obj', (), {'value': '100,50'})).value),
                        'nn_act': str(getattr(state, 'nn_act', type('obj', (), {'value': 'relu'})).value),
                        'nn_sol': str(getattr(state, 'nn_sol', type('obj', (), {'value': 'adam'})).value),
                        'nn_alpha': float(getattr(state, 'nn_alpha', type('obj', (), {'value': 0.0001})).value),
                        'nn_lr': float(getattr(state, 'nn_lr', type('obj', (), {'value': 0.001})).value),
                        'nn_iter': int(getattr(state, 'nn_iter', type('obj', (), {'value': 200})).value),
                    }
        
                    flat_selected_features = cont_features + dummy_features
        
                    loop = asyncio.get_event_loop()
                    cancel_event = threading.Event()
                    config_args['_cancel'] = cancel_event
                    state.stop_requested = asyncio.Event()
                    state.current_cancel_event = cancel_event

                    calc_future = loop.run_in_executor(None, execute_ml_math_core, state.df, algo, target, flat_selected_features, config_args)
                    # Évite un avertissement "exception never retrieved" si le run est abandonné
                    calc_future.add_done_callback(lambda f: f.cancelled() or f.exception())
                    stop_waiter = asyncio.ensure_future(state.stop_requested.wait())
                    done, _ = await asyncio.wait({calc_future, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)

                    if stop_waiter in done:
                        cancel_event.set()
                        state.algo_status_lbl.text = f"Run stopped by user ({algo})."
                        state.log(f"Run stopped by user ({algo}). Results discarded.")
                        return
                    stop_waiter.cancel()
                    try:
                        res = calc_future.result()
                    except RunCancelled:
                        state.algo_status_lbl.text = f"Run stopped by user ({algo})."
                        return
                
                    run_id = f"Run_{time.strftime('%H%M%S')}"
                    if run_id in state.run_history or any(r.get('run') == run_id for r in state.compare_table_ui.rows):
                        suffix = 2
                        while f"{run_id}_{suffix}" in state.run_history or any(r.get('run') == f"{run_id}_{suffix}" for r in state.compare_table_ui.rows):
                            suffix += 1
                        run_id = f"{run_id}_{suffix}"
                    state.run_history[run_id] = res
                    state.latest_run_by_algo[algo] = run_id

                    # Évite d'accumuler plus de MAX_RUNS_IN_MEMORY runs en RAM : les métriques restent dans le tableau
                    while len(state.run_history) > MAX_RUNS_IN_MEMORY:
                        oldest = next(iter(state.run_history))
                        del state.run_history[oldest]
                        for row in state.compare_table_ui.rows:
                            if row.get('run') == oldest:
                                row['in_memory'] = False
                        state.log(f"{oldest} removed from memory (only the {MAX_RUNS_IN_MEMORY} most recent runs are kept); its metrics stay in the table.")

                    for w in res.get('warnings', []):
                        ui.notify(w, type='warning', timeout=8000)
                        state.log(f"[{run_id}] {w}")

                    co2_val = res['metrics'].get('emissions', np.nan)
                    if co2_val is not None and not np.isnan(co2_val):
                        co2_str = f"{co2_val:.6f}" if co2_val >= 1e-5 else f"{co2_val:.2e}"
                    else:
                        co2_str = "N/A"

                    state.compare_table_ui.add_rows([{
                        'run': run_id, 
                        'algo': algo if res['validation']['type'] != 'kfold' else f"{algo} ({res['validation']['k']}-fold CV)",
                        'r2_tr': f"{res['metrics']['r2_tr']:.4f}", 
                        'mape_tr': fmt_pct(res['metrics']['mape_tr']),
                        'r2_te': f"{res['metrics']['r2_te']:.4f}", 
                        'rmse_te': f"{res['metrics']['rmse_te']:.4f}",
                        'mape_te': fmt_pct(res['metrics']['mape_te']),
                        'co2': co2_str,
                        'in_memory': True,
                    }])
                    refresh_kpis()
                    persist_session_state()
                    
                    state.algo_status_lbl.text = f"Model saved: {run_id}"
                    state.log(f"Pipeline completed successfully for {algo}.")

                    sync_predict_runs()
                    
                except Exception as ex:
                    ui.notify(f"Pipeline initiation failed: {str(ex)}", type='negative')
                    print(f"[CRITICAL ERROR] trigger_pipeline_execution crashed: {str(ex)}")
                    
                finally:
                    import gc
                    gc.collect()
                    state.btn_run.enable()
                    state.btn_stop.disable()

    def request_stop():
        stop_evt = getattr(state, 'stop_requested', None)
        if stop_evt is not None and not stop_evt.is_set():
            stop_evt.set()
            ui.notify('Stopping the run…', type='warning')

    # --- MÉTHODES UI LOCALES (SCOPÉES SUR state) ---
    def sync_all_comboboxes():
        if state.df is None: return
        cols = [str(c) for c in state.df.columns]
        num_cols = [str(c) for c in state.df.select_dtypes(include=[np.number]).columns]
        
        state.outlier_select.options = num_cols
        if num_cols: state.outlier_select.value = num_cols[0]
        state.outlier_select.update()
        
        state.main_target_select.options = cols
        if cols: state.main_target_select.value = cols[0]
        state.main_target_select.update()
        
        target = state.main_target_select.value
        suggested_cont = [c for c in num_cols if c != target and state.df[c].nunique() > 2]
        suggested_dummy = [c for c in cols if c != target and (c not in suggested_cont)]
        
        state.cont_scroll_area.clear()
        state.cont_checkboxes = {}
        with state.cont_scroll_area:
            for col in cols:
                is_checked = col in suggested_cont
                state.cont_checkboxes[col] = ui.checkbox(col, value=is_checked).classes('text-xs text-slate-300 block')
                
        state.dummy_scroll_area.clear()
        state.dummy_checkboxes = {}
        with state.dummy_scroll_area:
            for col in cols:
                is_checked = col in suggested_dummy
                state.dummy_checkboxes[col] = ui.checkbox(col, value=is_checked).classes('text-xs text-slate-300 block')

    async def import_main_dataset_from_event(e):
        try:
            file_obj = e.file
            raw_bytes = await file_obj.read()
            df_raw = await run.io_bound(_parse_csv_bytes, raw_bytes)
            
            # Conversion automatique des colonnes numériques en float32 dès l'import
            num_cols = df_raw.select_dtypes(include=[np.number]).columns
            df_raw[num_cols] = df_raw[num_cols].astype(np.float32)
            
            state.df = df_raw
            state.save_state("Import dataset")
            state.log(f"Dataset successfully loaded ({len(state.df)} rows, {len(state.df.columns)} variables).")
            sync_all_comboboxes()
        except Exception as ex:
            state.log(f"Dataset import failed: {str(ex)}")
            print(traceback.format_exc())

    async def import_predict_dataset_from_event(e):
        try:
            file_obj = e.file
            raw_bytes = await file_obj.read()
            state.df_predict = await run.io_bound(_parse_csv_bytes, raw_bytes)
            state.predict_file_lbl.text = f"Inference dataset validated ({len(state.df_predict)} rows)"
            state.log("Inference dataset loaded successfully.")
        except Exception as ex:
            ui.notify(f"Import error: {str(ex)}", type='negative')
            state.log(f"Failed to load inference dataset: {str(ex)}")

    def persist_session_state():
        try:
            stored_runs = []
            for r_id, r_data in state.run_history.items():
                m = r_data.get('metrics', {})
                clean_metrics = {}
                for k, v in m.items():
                    if isinstance(v, (np.floating, float)):
                        clean_metrics[k] = float(v) if not np.isnan(v) else None
                    elif isinstance(v, (np.integer, int)):
                        clean_metrics[k] = int(v)
                    elif isinstance(v, str):
                        clean_metrics[k] = v

                stored_runs.append({
                    'run_id': str(r_id),
                    'algo': str(r_data.get('model_name')),
                    'target_col': str(r_data.get('target_col')),
                    'metrics': clean_metrics
                })
            app.storage.user['saved_runs'] = stored_runs
        except Exception as ex:
            print(f"[STORAGE WARNING] Auto-save skipped: {ex}")

    def export_full_session_json():
        """Télécharge un fichier JSON contenant tous les benchmarks et métriques."""
        if not state.run_history and not state.compare_table_ui.rows:
            return ui.notify("No session results to export!", type='warning')
        
        export_payload = {
            "timestamp": datetime.now().isoformat(),
            "table_rows": state.compare_table_ui.rows,
            "runs": []
        }
        for r_id, r_data in state.run_history.items():
            export_payload["runs"].append({
                "run_id": r_id,
                "model_name": r_data.get("model_name"),
                "target_col": r_data.get("target_col"),
                "metrics": r_data.get("metrics", {})
            })

        json_str = json.dumps(export_payload, indent=2)
        ui.download(json_str.encode('utf-8'), f"EcoRETINA_Session_{time.strftime('%Y%m%d_%H%M%S')}.json")
        ui.notify("Session file exported successfully!", type='positive')

    async def import_session_json_from_event(e):
        """Restaure une session sauvegardée depuis un fichier JSON."""
        try:
            raw_bytes = await e.file.read()
            data = json.loads(raw_bytes.decode('utf-8'))
            
            # Restauration des lignes du tableau de comparaison
            if "table_rows" in data:
                state.compare_table_ui.rows.clear()
                for row in data["table_rows"]:
                    row = dict(row)
                    if row.get('run') not in state.run_history:
                        row['in_memory'] = False
                    state.compare_table_ui.add_rows([row])
                state.compare_table_ui.update()
                refresh_kpis()

            ui.notify(f"Restored {len(data.get('table_rows', []))} runs from session backup!", type='positive')
            state.log("Session backup loaded successfully.")
        except Exception as ex:
            ui.notify(f"Failed to restore session: {str(ex)}", type='negative')

    def toggle_split_view(strategy):
        state.split_strategy = strategy
        if strategy == 'Train/Test Split':
            state.split_container_ui.remove_class('hidden')
            state.kfold_container_ui.add_class('hidden')
        else:
            state.split_container_ui.add_class('hidden')
            state.kfold_container_ui.remove_class('hidden')

    def on_outlier_variable_select(e):
        if state.df is None or not e.value: 
            return
            
        col = e.value
        try:
            stats_desc = state.df[col].describe()
            stats_html = (
                f"<div class='font-mono text-xs text-emerald-400 bg-black/40 p-3 rounded-xl border border-slate-800/80 leading-relaxed'>"
                f"<b>📊 DESCRIPTIVE STATISTICS FOR '{col.upper()}'</b><br>"
                f"--------------------------------------------------<br>"
                f"  Count    : {int(stats_desc.get('count', 0)):<12} |    Min      : {stats_desc.get('min', 0):.4f}<br>"
                f"  Mean     : {stats_desc.get('mean', 0):<12.4f} |    25% (Q1) : {stats_desc.get('25%', 0):.4f}<br>"
                f"  Std Dev  : {stats_desc.get('std', 0):<12.4f} |    50% (Med): {stats_desc.get('50%', 0):.4f}<br>"
                f"  Variance : {state.df[col].var():<12.4f} |    75% (Q3) : {stats_desc.get('75%', 0):.4f}<br>"
                f"  Skewness : {state.df[col].skew():<12.4f} |    Max      : {stats_desc.get('max', 0):.4f}"
                f"</div>"
            )
            state.outlier_stats_area.content = stats_html
            state.outlier_stats_area.update()
            
            state.outlier_min.placeholder = f"Min: {stats_desc.get('min', 0):.2f}"
            state.outlier_max.placeholder = f"Max: {stats_desc.get('max', 0):.2f}"
            state.outlier_min.update()
            state.outlier_max.update()
        except Exception as ex:
            state.outlier_stats_area.content = f"<div class='text-red-400 font-mono text-xs'>Error computing statistics: {str(ex)}</div>"
            state.outlier_stats_area.update()

    def process_outliers():
        if state.df is None or not state.outlier_select.value: 
            return
            
        col = state.outlier_select.value
        raw_min = state.outlier_min.value
        raw_max = state.outlier_max.value
        
        if raw_min is None and raw_max is None: 
            return ui.notify("Please specify at least a Lower or an Upper boundary!", type='warning')
        
        state.save_state(f"Outliers on {col}")
        action_type = state.outlier_action.value
        
        if 'Winsorize' in action_type:
            mn = float(raw_min) if raw_min is not None else float(state.df[col].min())
            mx = float(raw_max) if raw_max is not None else float(state.df[col].max())
            state.df[col] = state.df[col].clip(lower=mn, upper=mx)
            state.log(f"Outlier filter (Winsorize) applied on '{col}' [{mn}, {mx}].")
        else:
            initial_len = len(state.df)
            if raw_min is not None:
                state.df = state.df[state.df[col] >= float(raw_min)]
            if raw_max is not None:
                state.df = state.df[state.df[col] <= float(raw_max)]
                
            dropped_rows = initial_len - len(state.df)
            state.log(f"Outlier filter (Truncate) applied on '{col}'. {dropped_rows} rows removed.")
            
        sync_all_comboboxes()

    def view_main_data():
        if state.df is None:
            return ui.notify("No dataset loaded!", type='warning')

        with ui.dialog() as dialog, ui.card().classes('w-11/12 max-w-5xl bg-slate-900 rounded-2xl text-white p-4'):
            with ui.row().classes('w-full justify-between items-center pb-2 border-b border-slate-800'):
                ui.label('Dataset Preview, Descriptive Statistics & Distributions').classes('eco-title')
                ui.button(icon='close', on_click=dialog.close).props('flat round dense').classes('text-slate-400 hover:text-white')

            with ui.tabs().classes('w-full text-slate-300') as view_tabs:
                t_prev = ui.tab('Preview (Top 50)')
                t_stats = ui.tab('Descriptive Statistics')
                t_charts = ui.tab('Distribution Plots')

            with ui.tab_panels(view_tabs, value=t_prev).classes('w-full bg-transparent mt-2'):
                
                # 1. Preview Top 50
                with ui.tab_panel(t_prev):
                    clean_cols = [{'name': str(c), 'label': str(c), 'field': str(c), 'align': 'left', 'sortable': True} for c in state.df.columns]
                    preview_df = state.df.head(50).fillna('—')
                    clean_rows = []
                    for row in preview_df.to_dict('records'):
                        clean_rows.append({
                            str(k): (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
                            for k, v in row.items()
                        })
                    
                    # ui.table direct sans scroll_area autour pour éviter le bug de hauteur 0px
                    ui.table(
                        columns=clean_cols,
                        rows=clean_rows,
                        pagination={'rowsPerPage': 15}
                    ).props('dense flat bordered dark').classes('w-full max-h-[55vh] bg-slate-950')

                # 2. Descriptive Statistics (avec Obs N)
                with ui.tab_panel(t_stats):
                    num_df = state.df.select_dtypes(include=[np.number])
                    if not num_df.empty:
                        stats_df = num_df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(4)
                        stats_df.reset_index(inplace=True)
                        stats_df['count'] = stats_df['count'].astype(int)
                        stats_df.rename(columns={
                            'index': 'Variable', 
                            'count': 'Obs (N)', 
                            '25%': 'Q1 (25%)', 
                            '50%': 'Median', 
                            '75%': 'Q3 (75%)'
                        }, inplace=True)

                        stats_cols = [{'name': str(c), 'label': str(c), 'field': str(c), 'align': 'center', 'sortable': True} for c in stats_df.columns]
                        stats_rows = [{str(k): str(v) for k, v in r.items()} for r in stats_df.to_dict('records')]

                        ui.table(
                            columns=stats_cols,
                            rows=stats_rows,
                            pagination={'rowsPerPage': 15}
                        ).props('dense flat bordered dark').classes('w-full max-h-[55vh] bg-slate-950')
                    else:
                        ui.label('No numerical variables found.').classes('text-slate-400 p-4')

                # 3. Distribution Plots (à la demande pour protéger la RAM)
                with ui.tab_panel(t_charts):
                    num_df = state.df.select_dtypes(include=[np.number])
                    if not num_df.empty:
                        cols = list(num_df.columns)
                        chart_box = ui.column().classes('w-full items-center')

                        def render_single_histogram(var_name):
                            chart_box.clear()
                            if not var_name or var_name not in num_df.columns:
                                return
                            with chart_box:
                                fig, ax = plt.subplots(figsize=(7, 3.2), facecolor='#0f172a')
                                ax.hist(num_df[var_name].dropna(), bins=20, color='#38bdf8', edgecolor='white', alpha=0.85)
                                ax.set_title(f'Distribution: {var_name}', color='white', fontsize=11, fontweight='bold')
                                ax.set_facecolor('#1e293b')
                                ax.tick_params(colors='white', labelsize=8)
                                fig.tight_layout(pad=1.5)
                                
                                buf = io.BytesIO()
                                fig.savefig(buf, format='png', bbox_inches='tight', dpi=85)
                                plt.close(fig)
                                del fig, ax
                                gc.collect()
                                buf.seek(0)
                                b64 = base64.b64encode(buf.read()).decode('utf-8')
                                ui.image(f'data:image/png;base64,{b64}').classes('w-full max-w-xl rounded-xl shadow-lg mt-2')

                        with ui.row().classes('items-center gap-4 mb-2'):
                            ui.label('Select Variable:').classes('text-sm text-slate-300 font-semibold')
                            ui.select(options=cols, value=cols[0], on_change=lambda e: render_single_histogram(e.value)).classes('w-60 bg-slate-800 rounded-lg text-white')
                        
                        render_single_histogram(cols[0])
                    else:
                        ui.label('No numerical variables available to plot.').classes('text-slate-400 p-4')

            ui.button('Close', on_click=dialog.close).classes('bg-slate-800 rounded-xl self-end mt-4')

        dialog.open()

    def apply_undo():
        if state.history:
            act, prev = state.history.pop()
            state.future.append((act, state.df.copy(deep=True)))
            state.df = prev.copy(deep=True)
            state.log(f"[UNDO] Reverted: {act}")
            sync_all_comboboxes()

    def apply_redo():
        if state.future:
            act, nxt = state.future.pop()
            state.history.append((act, state.df.copy(deep=True)))
            state.df = nxt.copy(deep=True)
            state.log(f"[REDO] Restored: {act}")
            sync_all_comboboxes()

    def refresh_algo_param_view():
        algo = state.algo_choice.value
        state.param_options_frame.clear()
        
        with state.param_options_frame:
            if algo == 'EcoRETINA':
                # Ligne 1
                state.eco_loss = ui.select(['mse', 'mae', 'MAPE', 'AIC', 'BIC'], value='mse', label='Loss').classes('w-28 rounded-xl')
                state.eco_reg_type = ui.select(['linear', 'logit', 'probit'], value='linear', label='Reg Type').classes('w-28 rounded-xl')
                state.eco_cross_dummy = ui.select(['False', 'True'], value='False', label='Cross Dummy').classes('w-28 rounded-xl')
                state.eco_cov_type = ui.select(['nonrobust', 'HC0', 'HC1', 'HC2', 'HC3'], value='nonrobust', label='Cov Type').classes('w-28 rounded-xl')
                
                # Ligne 2
                state.eco_params = ui.input(label='Params (list)', value='[-1.0, 0.0, 1.0]').classes('w-32 rounded-xl')
                state.eco_max_r2 = ui.number(label='Max R²', value=0.99, format='%.2f').classes('w-24 rounded-xl')
                state.eco_grid = ui.number(label='Grid Step', value=0.005, format='%.4f').classes('w-24 rounded-xl')
                state.eco_seed = ui.number(label='Seed', value=8).classes('w-20 rounded-xl')
                
                # Ligne 3
                state.eco_max_instances = ui.number(label='Max Inst.', value=100000).classes('w-28 rounded-xl')
                state.eco_max_reg = ui.number(label='Max Reg', value=100).classes('w-24 rounded-xl')
                state.eco_chunk_size = ui.number(label='Chunk Size', value=500).classes('w-24 rounded-xl')
                state.eco_model_step = ui.number(label='Model Step', value=1).classes('w-24 rounded-xl')
                
                # Ligne 4 (Gestion des zéros et non-linéarités)
                state.eco_handle_zeros = ui.select(['prevent_division', 'translate', 'drop_rows'], value='prevent_division', label='Handle Zeros').classes('w-36 rounded-xl')
                state.eco_epsilon = ui.input(label='Epsilon (Shift)', value='auto').classes('w-28 rounded-xl')
                state.eco_add_log = ui.select(['False', 'True'], value='False', label='Add Logs (ln)').classes('w-28 rounded-xl')
                state.eco_add_relu = ui.select(['False', 'True'], value='False', label='Add ReLU').classes('w-28 rounded-xl')
                
            elif algo in ['OLS', 'Lasso', 'Ridge', 'ElasticNet']:
                state.ols_fit_intercept = ui.select(['True', 'False'], value='True', label='Fit Intercept').classes('w-32 rounded-xl')
                if algo != 'OLS':
                    state.alpha_input = ui.number(label='Alpha (Penalty)', value=0.01, format='%.4f').classes('w-28 rounded-xl')
                if algo in ['Lasso', 'ElasticNet', 'Ridge']:
                    state.max_iter_input = ui.number(label='Max Iterations', value=1000).classes('w-28 rounded-xl')
                    state.tol_input = ui.number(label='Tolerance', value=0.0001, format='%.5f').classes('w-28 rounded-xl')
                if algo == 'Ridge':
                    state.ridge_solver = ui.select(['auto', 'svd', 'cholesky', 'lsqr', 'sag'], value='auto', label='Solver').classes('w-32 rounded-xl')
                if algo == 'ElasticNet':
                    state.en_l1_ratio = ui.number(label='L1 Ratio', value=0.5, format='%.2f').classes('w-24 rounded-xl')
    
            elif algo == 'XGBoost':
                state.xgb_n = ui.number(label='Estimators', value=100).classes('w-24 rounded-xl')
                state.xgb_depth = ui.number(label='Max Depth', value=6).classes('w-24 rounded-xl')
                state.xgb_lr = ui.number(label='Learning Rate', value=0.1, format='%.2f').classes('w-24 rounded-xl')
                state.xgb_subsample = ui.number(label='Subsample', value=1.0, format='%.2f').classes('w-24 rounded-xl')
                state.xgb_colsample = ui.number(label='Colsample', value=1.0, format='%.2f').classes('w-24 rounded-xl')
                state.xgb_gamma = ui.number(label='Gamma', value=0.0, format='%.2f').classes('w-24 rounded-xl')
                state.xgb_alpha = ui.number(label='Alpha (L1)', value=0.0, format='%.2f').classes('w-24 rounded-xl')
                state.xgb_lambda = ui.number(label='Lambda (L2)', value=1.0, format='%.2f').classes('w-24 rounded-xl')
    
            elif algo == 'Random Forest':
                state.rf_n_estimators = ui.number(label='Estimators', value=100).classes('w-24 rounded-xl')
                state.rf_max_depth = ui.number(label='Max Depth (0=None)', value=12).classes('w-28 rounded-xl')
                state.rf_min_split = ui.number(label='Min Split', value=2).classes('w-24 rounded-xl')
                state.rf_min_leaf = ui.number(label='Min Leaf', value=1).classes('w-24 rounded-xl')
                state.rf_max_features = ui.select(['1.0', 'sqrt', 'log2'], value='1.0', label='Max Features').classes('w-28 rounded-xl')
    
            elif algo == 'Neural Network':
                state.nn_layers = ui.input(label='Hidden Layers', value='100, 50').classes('w-32 rounded-xl')
                state.nn_act = ui.select(['relu', 'tanh', 'logistic', 'identity'], value='relu', label='Activation').classes('w-32 rounded-xl')
                state.nn_sol = ui.select(['adam', 'sgd', 'lbfgs'], value='adam', label='Solver').classes('w-32 rounded-xl')
                state.nn_alpha = ui.number(label='Alpha (L2)', value=0.0001, format='%.5f').classes('w-28 rounded-xl')
                state.nn_lr = ui.number(label='Learning Rate', value=0.001, format='%.4f').classes('w-28 rounded-xl')
                state.nn_iter = ui.number(label='Max Iterations', value=200).classes('w-28 rounded-xl')

    def clear_all_runs():
        state.compare_table_ui.rows.clear()
        state.compare_table_ui.update()
        state.run_history.clear()
        state.latest_run_by_algo.clear()
        persist_session_state()
        sync_predict_runs()
        refresh_kpis()
        state.log("Benchmark table and trained models cleared.")

    def refresh_kpis():
        """Tuiles du haut de l'onglet Compare : meilleur R² test, plus faible MAPE test, CO₂ total, runs en mémoire."""
        if getattr(state, 'kpi', None) is None:
            return
        rows = state.compare_table_ui.rows

        def _num(v):
            try:
                return float(str(v).replace('⭐', '').replace('★', '').replace('%', '').strip())
            except ValueError:
                return None

        r2 = [(_num(r.get('r2_te')), r.get('run')) for r in rows]
        r2 = [x for x in r2 if x[0] is not None and np.isfinite(x[0])]
        mape = [(_num(r.get('mape_te')), r.get('run')) for r in rows]
        mape = [x for x in mape if x[0] is not None and np.isfinite(x[0])]
        co2 = [c for c in (_num(r.get('co2')) for r in rows) if c is not None and np.isfinite(c)]

        best = max(r2) if r2 else None
        low = min(mape) if mape else None
        total_g = sum(co2) * 1000  # kg -> g

        def _fmt_mass(g):
            if g >= 1:
                return f"{g:.3g} g"
            if g >= 1e-3:
                return f"{g * 1e3:.3g} mg"
            return f"{g * 1e6:.3g} µg"
        tiles = {
            'r2': (f"{best[0]:.3f}" if best else '–', f"{best[1]}" if best else 'no run yet'),
            'mape': (f"{low[0]:.2f}%" if low else '–', f"{low[1]}" if low else 'no run yet'),
            'co2': (_fmt_mass(total_g) if co2 else '–', f"CO₂eq · {len(co2)} run(s)" if co2 else 'not measured'),
            'mem': (f"{len(state.run_history)} / {MAX_RUNS_IN_MEMORY}", f"{len(rows)} run(s) in the table"),
        }
        for key, (value, sub) in tiles.items():
            state.kpi[key][0].text = value
            state.kpi[key][1].text = sub

    def export_all_residuals():
        """Un seul CSV (format long) avec les résidus Train/Test de tous les runs de la session."""
        frames = [build_residuals_dataframe(r_id, r_data) for r_id, r_data in state.run_history.items()]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return ui.notify("No residuals available: run at least one model in this session.", type='warning')
        df_all = pd.concat(frames, ignore_index=True)
        fname = f"EcoRETINA_Residuals_AllRuns_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        ui.download(df_all.to_csv(index=False, float_format='%.6g').encode('utf-8'), fname)
        ui.notify(f"Residuals of {len(frames)} run(s) exported: {fname}", type='positive')

    def export_comparison_matrix():
        if not state.compare_table_ui.rows: return ui.notify("No comparison data available", type='warning')
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Run_ID', 'Algorithm', 'R2_Train', 'R2_Test', 'MAPE_Test', 'CO2_kg'])
        for r in state.compare_table_ui.rows:
            writer.writerow([r['run'], r['algo'], r['r2_tr'], r['r2_te'], r['mape_te'], r['co2']])
        ui.download(output.getvalue().encode('utf-8'), 'ML_Workbench_Benchmark.csv')

    def sync_predict_runs():
        runs = list(state.run_history.keys())
        state.predict_run_select.options = runs
        if runs:
            # Sélectionne le dernier modèle entraîné par défaut
            state.predict_run_select.value = runs[-1]
            ui.notify(f"Found {len(runs)} trained model(s) ready for prediction.", type='positive')
        else:
            state.predict_run_select.value = None
            ui.notify("No trained models found! Run a model in the Models section first.", type='warning')
        
        # FORCER le rafraîchissement visuel dans Quasar / NiceGUI
        state.predict_run_select.update()

    def execute_inference_process():
        if state.df_predict is None:
            return ui.notify("Please load an inference dataset first!", type='warning')
        run_id = state.predict_run_select.value
        if not run_id:
            return ui.notify("Please select a trained model!", type='warning')

        run_data = state.run_history.get(run_id)
        if not run_data:
            return ui.notify(f"Run {run_id} not found in memory!", type='warning')

        raw_feats = run_data['raw_features']
        model = run_data['model']
        target_col = run_data['target_col']

        # Vérification des colonnes nécessaires
        missing_cols = [c for c in raw_feats if c not in state.df_predict.columns]
        if missing_cols:
            return ui.notify(f"Missing features in prediction dataset: {missing_cols[:3]}...", type='negative')

        try:
            X_df = state.df_predict[raw_feats].apply(pd.to_numeric, errors='coerce')
            n_missing = int(X_df.isna().any(axis=1).sum())
            X_new = np.ascontiguousarray(X_df.fillna(0).values, dtype=np.float32)
            if n_missing:
                ui.notify(f"{n_missing} row(s) with missing or non-numeric values: replaced by 0 for prediction.", type='warning')

            # EcoRETINA : un zéro inédit sur une variable affectée d'une puissance négative donne une prédiction aberrante
            if run_data.get('model_name') == 'EcoRETINA' and any(p < 0 for p in getattr(model, 'params', [])):
                trained_zero_cols = set(getattr(model, 'cols_with_zeros_', [])) | set(getattr(model, 'translations_', {}).keys())
                risky = [raw_feats[c] for c in getattr(model, 'con_cols_indices', [])
                         if c not in trained_zero_cols and (X_new[:, c] == 0).any()]
                if risky:
                    ui.notify(f"Warning: zeros in {', '.join(risky[:3])} were not seen during training; "
                              "predictions for these rows may be unreliable (negative powers).", type='warning', timeout=10000)

            predict_fn = run_data.get('predict_fn')
            if predict_fn is None:
                return ui.notify("This run cannot be used for prediction (restored from a session file).", type='warning')
            preds = np.asarray(predict_fn(X_new), dtype=np.float64).flatten()
            pred_col = f"Predicted_{target_col}_{run_id}"
            state.df_predict[pred_col] = preds

            # Évaluation out-of-sample si la variable cible est présente dans le dataset
            eval_metrics = {}
            if target_col in state.df_predict.columns:
                y_all = pd.to_numeric(state.df_predict[target_col], errors='coerce').values
                mask = np.isfinite(y_all)
                y_true, preds_eval = y_all[mask], preds[mask]
                if mask.sum() >= 2:
                    oos_r2 = float(r2_score(y_true, preds_eval))
                    oos_rmse = float(np.sqrt(mean_squared_error(y_true, preds_eval)))
                    oos_mape = safe_mape(y_true, preds_eval)
                    eval_metrics = {
                        'oos_r2': oos_r2,
                        'oos_rmse': oos_rmse,
                        'oos_mape': oos_mape,
                        'y_true': y_true,
                        'preds': preds_eval
                    }
                    ui.notify(f"Inference complete! Out-of-sample R²: {oos_r2:.4f} | RMSE: {oos_rmse:.2f}", type='positive')
                else:
                    ui.notify(f"Predictions generated in column '{pred_col}'!", type='positive')
            else:
                ui.notify(f"Predictions generated in column '{pred_col}'! (Target not found for OOS evaluation)", type='info')

            state.last_prediction_eval = {
                'run_id': run_id,
                'target_col': target_col,
                'pred_col': pred_col,
                'metrics': eval_metrics
            }

        except Exception as ex:
            ui.notify(f"Inference calculation error: {str(ex)}", type='negative')
            print(f"[PREDICT ERROR]: {traceback.format_exc()}")

    def view_predict_data():
        if state.df_predict is None:
            return ui.notify("No prediction dataset loaded!", type='warning')

        last_eval = getattr(state, 'last_prediction_eval', None)
        has_metrics = last_eval and last_eval.get('metrics') and 'oos_r2' in last_eval['metrics']

        with ui.dialog() as dialog:
            with ui.card().classes('w-11/12 max-w-5xl max-h-[90vh] bg-slate-900 border border-slate-700 rounded-2xl text-white p-4 flex flex-col'):
                with ui.row().classes('w-full justify-between items-center pb-2 border-b border-slate-800'):
                    ui.label('Prediction Evaluation & Inferred Dataset').classes('eco-title')
                    ui.button(icon='close', on_click=dialog.close).props('flat round dense').classes('text-slate-400 hover:text-white')

                with ui.tabs().classes('w-full text-slate-300') as p_tabs:
                    t_eval = ui.tab('Accuracy & Charts')
                    t_data = ui.tab('Data Table (Top 50)')

                with ui.tab_panels(p_tabs, value=t_eval if has_metrics else t_data).classes('w-full bg-slate-950/60 p-4 rounded-xl flex-grow overflow-auto'):
                    
                    # Onglet Métriques et Graphiques
                    with ui.tab_panel(t_eval):
                        if has_metrics:
                            m = last_eval['metrics']
                            with ui.row().classes('w-full justify-around mb-4 bg-slate-900/80 p-3 rounded-xl border border-slate-800 text-center'):
                                with ui.column().classes('items-center'):
                                    ui.label('Out-of-Sample R²').classes('text-xs text-slate-400 uppercase font-bold')
                                    ui.label(f"{m['oos_r2']:.4f}").classes('text-xl font-mono font-bold text-emerald-400')
                                with ui.column().classes('items-center'):
                                    ui.label('OOS RMSE').classes('text-xs text-slate-400 uppercase font-bold')
                                    ui.label(f"{m['oos_rmse']:.4f}").classes('text-xl font-mono font-bold text-cyan-400')
                                with ui.column().classes('items-center'):
                                    ui.label('OOS MAPE').classes('text-xs text-slate-400 uppercase font-bold')
                                    ui.label(fmt_pct(m['oos_mape'])).classes('text-xl font-mono font-bold text-amber-400')

                            plot_b64 = generate_prediction_plot_base64(m['y_true'], m['preds'], last_eval['target_col'])
                            ui.image(f'data:image/png;base64,{plot_b64}').classes('w-full rounded-xl shadow-xl')
                        else:
                            ui.label('No ground truth target found in the prediction dataset to compute Out-of-Sample statistics.').classes('text-slate-400 italic text-center p-6')

                    # Onglet Tableau
                    with ui.tab_panel(t_data):
                        clean_records = [{str(k): (f"{v:.4f}" if isinstance(v, float) else str(v)) for k, v in row.items()} 
                                         for row in state.df_predict.head(50).to_dict('records')]
                        ui.table(
                            columns=[{'name': str(c), 'label': str(c), 'field': str(c)} for c in state.df_predict.columns],
                            rows=clean_records
                        ).classes('w-full bg-slate-950 rounded-xl overflow-hidden')

        dialog.open()

    def export_predicted_csv():
        if state.df_predict is None: return
        csv_buf = io.StringIO()
        state.df_predict.to_csv(csv_buf, index=False)
        ui.download(csv_buf.getvalue().encode('utf-8'), 'EcoRETINA_Predictions_Output.csv')

    def show_manual_chapter(idx, open_tab=False):
        idx = max(0, min(int(idx), len(MANUAL_CHAPTERS) - 1))
        state.manual_idx = idx
        if open_tab:
            main_tabs.set_value('tutorial')
        if getattr(state, 'manual_view', None) is None:
            return
        title, body = MANUAL_CHAPTERS[idx]
        state.manual_view.clear()
        with state.manual_view:
            ui.label(f"{idx + 1}. {title}").classes('text-2xl font-bold text-slate-100 mb-2')
            ui.markdown(body).classes('w-full text-slate-300')
        if state.manual_select.value != idx:
            state.manual_select.value = idx
        state.manual_prev_btn.set_enabled(idx > 0)
        state.manual_next_btn.set_enabled(idx < len(MANUAL_CHAPTERS) - 1)

    # --- RENDU VISUEL ET PANNEAUX ---
    with ui.header().classes('bg-slate-950 text-slate-200 items-center justify-between px-4 py-2 border-b border-slate-800 no-wrap'):
        with ui.row().classes('items-center gap-3 no-wrap'):
            ui.button(icon='menu', on_click=lambda: left_drawer.toggle()).props('flat round color=grey-5 aria-label="Toggle navigation"')
            ui.html('<svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="12" fill="none" stroke="#5FD39A" stroke-width="2"/><circle cx="14" cy="14" r="5" fill="#5FD39A"/></svg>')
            ui.html('<span class="eco-brand">Eco-RETINA <span style="color:#8FA39A;font-weight:500">Cloud</span></span>')
        with ui.row().classes('items-center gap-1 no-wrap'):
            ui.button(icon='undo', on_click=apply_undo).props('flat round color=grey-4').tooltip('Undo')
            ui.button(icon='redo', on_click=apply_redo).props('flat round color=grey-4').tooltip('Redo')
            ui.button(icon='download', on_click=export_full_session_json).props('flat round color=grey-4').tooltip('Export session (.json)')

            with ui.dialog() as restore_dialog, ui.card().classes('bg-slate-900 border border-slate-700 text-white p-4 rounded-2xl'):
                ui.label('Restore Session Backup (.json)').classes('eco-title mb-2')
                ui.upload(label='Select Backup File', on_upload=lambda e: (restore_dialog.close(), import_session_json_from_event(e))).classes('w-full rounded-xl')
                ui.button('Cancel', on_click=restore_dialog.close).classes('mt-2 self-end rounded-xl bg-slate-800')

            ui.button(icon='upload_file', on_click=restore_dialog.open).props('flat round color=grey-4').tooltip('Restore session')
            ui.button('AI Copilot', icon='smart_toy', on_click=lambda: right_drawer.toggle()) \
                .props('unelevated no-caps color=primary text-color=black').classes('ml-2 rounded-lg')


    NAV_ITEMS = [
        ('Workspace', [('t_data', 'Data', 'table_chart'), ('t_algo', 'Models', 'tune'),
                       ('t_compare', 'Compare', 'leaderboard'), ('t_predict', 'Predict', 'online_prediction')]),
        ('Tools', [('logs', 'Activity log', 'receipt_long'), ('tutorial', 'User manual', 'menu_book')]),
    ]
    nav_buttons = {}

    def nav_go(key):
        if key in ('logs', 'tutorial'):
            main_tabs.set_value(key)
        else:
            main_tabs.set_value('workspace')
            step_panels.set_value(key)
            if key == 't_predict':
                sync_predict_runs()

    def refresh_nav(_=None):
        active = main_tabs.value if main_tabs.value != 'workspace' else step_panels.value
        for key, btn in nav_buttons.items():
            if key == active:
                btn.classes(add='eco-nav-active')
            else:
                btn.classes(remove='eco-nav-active')

    with ui.left_drawer(value=True, bordered=True).props('width=240').classes('bg-slate-950 px-3 py-2 text-slate-200 flex flex-col') as left_drawer:
        for section, items in NAV_ITEMS:
            ui.label(section).classes('eco-nav-section')
            for key, label, icon in items:
                nav_buttons[key] = ui.button(label, icon=icon, color=None, on_click=lambda k=key: nav_go(k)) \
                    .props('flat no-caps align=left').classes('w-full eco-nav')
        with ui.expansion('Manual chapters', icon='list').props('dense').classes('w-full text-sm text-slate-400 mt-1'):
            for _idx, (_title, _) in enumerate(MANUAL_CHAPTERS):
                ui.button(f"{_idx + 1}. {_title}", color=None, on_click=lambda _i=_idx: show_manual_chapter(_i, open_tab=True)) \
                    .props('flat no-caps align=left dense').classes('w-full text-xs text-slate-300')

        ui.space()
        with ui.column().classes('gap-1 px-2 pt-4 pb-2 border-t border-slate-800 w-full'):
            ui.label('Authors').classes('eco-nav-section p-0')
            ui.link('Maxime Elek', 'mailto:maxime.elek@gmail.com').classes('text-xs text-slate-300 hover:text-emerald-400')
            ui.link('Jules Bernadac', 'mailto:jules.bernadac@gmail.com').classes('text-xs text-slate-300 hover:text-emerald-400')
            ui.label('Original Eco-RETINA').classes('eco-nav-section p-0 pt-2')
            ui.label('Teodosio Pérez-Amaral · Javier Capilla').classes('text-xs text-slate-300')

    with ui.right_drawer(value=False).classes('bg-slate-900/90 backdrop-blur-md p-4 text-white rounded-l-3xl border-l border-slate-800') as right_drawer:
        ui.label('AI Copilot').classes('eco-title mb-2')
        provider_ui = ui.select(["Google Gemini", "OpenAI (ChatGPT)", "Groq", "Claude (Anthropic)"], value="Google Gemini").classes('w-full rounded-xl')
        key_ui = ui.input(placeholder='API Key', password=True).classes('w-full rounded-xl')
        
        chat_container = ui.scroll_area().classes('w-full h-96 bg-slate-950/60 p-3 rounded-2xl border border-slate-800 my-4 shadow-inner')
        
        async def connect_ai():
            if not key_ui.value: return ui.notify("Missing API Key!", type='warning')
            state.ai_agent = EcoRetinaChatAgent(key_ui.value, provider_ui.value)
            state.log(f"AI Agent successfully connected via {provider_ui.value}")
        
        ui.button('Connect AI Agent', on_click=connect_ai).classes('w-full bg-emerald-600 rounded-xl font-bold shadow-lg shadow-emerald-500/20')
        
        async def submit_chat():
            msg = state.chat_input.value.strip()
            if not msg or not state.ai_agent: 
                return
                
            state.chat_input.disable()
            state.chat_send_btn.disable()
            
            with chat_container:
                ui.label(f"User: {msg}").classes('text-blue-400 font-bold block mt-2 text-sm')
                ai_bubble = ui.label("⏳ Thinking...").classes(
                    'text-slate-200 block ml-2 bg-slate-800/80 p-3 rounded-2xl text-sm border border-slate-700/50'
                )
                chat_container.scroll_to(percent=1.0)
                
            state.chat_input.value = ''
            
            loop = asyncio.get_event_loop()
            agent = state.ai_agent
            n_before = len(agent.history)
            await loop.run_in_executor(None, run_ai_task, build_ai_context() + msg, ai_bubble)

            # Exécution des commandes [CMD_...] renvoyées par l'IA
            if len(agent.history) > n_before and agent.history[-1].get('role') == 'assistant':
                reply = agent.history[-1]['content']
                clean_reply, executed = apply_ai_commands(reply)
                if executed or clean_reply != reply:
                    ai_bubble.text = clean_reply + ("\n\n" + "\n".join(executed) if executed else "")
                    ai_bubble.update()

            state.chat_input.enable()
            state.chat_send_btn.enable()
            chat_container.scroll_to(percent=1.0)

        chat_row = ui.row().classes('w-full mt-4 items-center gap-2 no-wrap')
        with chat_row:
            state.chat_input = ui.input(placeholder='Ask a question...').classes('flex-grow rounded-xl')
            state.chat_send_btn = ui.button('Send', on_click=submit_chat).classes('bg-emerald-600 rounded-xl font-bold px-4')
            
        state.chat_input.on('keydown.enter', submit_chat)

        def build_ai_context():
            """Contexte invisible joint à chaque question : colonnes du dataset et dernier run."""
            parts = []
            if state.df is not None:
                cols = [f"{c} ({'numeric' if pd.api.types.is_numeric_dtype(state.df[c]) else 'text'})" for c in state.df.columns[:80]]
                more = f" ... (+{len(state.df.columns) - 80} more)" if len(state.df.columns) > 80 else ""
                parts.append(f"Dataset: {len(state.df)} rows. Columns: {', '.join(cols)}{more}.")
            else:
                parts.append("No dataset loaded yet.")
            if state.run_history:
                r_id = list(state.run_history.keys())[-1]
                r = state.run_history[r_id]
                m = r.get('metrics', {})
                val = r.get('validation') or {}
                val_txt = f"{val.get('k')}-fold CV" if val.get('type') == 'kfold' else "train/test split"
                parts.append(
                    f"Last run {r_id}: {r.get('model_name')} on target {r.get('target_col')} ({val_txt}); "
                    f"R2 train {m.get('r2_tr', float('nan')):.4f}, R2 test {m.get('r2_te', float('nan')):.4f}, "
                    f"RMSE test {m.get('rmse_te', float('nan')):.4f}, MAPE test {fmt_pct(m.get('mape_te'))}, "
                    f"Shapiro-Wilk p {m.get('norm_p_val', float('nan')):.4f}, emissions {m.get('emissions', 0):.2e} kgCO2eq."
                )
            return "[WORKBENCH CONTEXT - " + " ".join(parts) + "]\n\nUser question: "

        def _match_column(name):
            name = str(name).strip().strip('\'"')
            if state.df is None:
                return None
            if name in state.df.columns:
                return name
            lower = {str(c).lower(): c for c in state.df.columns}
            return lower.get(name.lower())

        def apply_ai_commands(reply):
            """Exécute les balises [CMD_DROP_COL:x], [CMD_DROP_NA], [CMD_ENCODE:x] et renvoie (texte nettoyé, compte rendu)."""
            pattern = re.compile(r'\[CMD_(DROP_COL|DROP_NA|ENCODE)(?::([^\]]*))?\]')
            commands = pattern.findall(reply)
            clean = pattern.sub('', reply).strip()
            report = []
            if not commands:
                return clean, report
            if state.df is None:
                return clean, ["⚠ No dataset loaded: the requested action was not executed."]
            changed = False
            for cmd, arg in commands:
                try:
                    if cmd == 'DROP_NA':
                        n0 = len(state.df)
                        state.save_state("AI: drop rows with missing values")
                        state.df = state.df.dropna()
                        report.append(f"✔ Executed: dropped {n0 - len(state.df)} row(s) with missing values.")
                        changed = True
                        continue
                    col = _match_column(arg)
                    if col is None:
                        report.append(f"⚠ Not executed: column '{arg}' not found.")
                        continue
                    if cmd == 'DROP_COL':
                        state.save_state(f"AI: drop column {col}")
                        state.df = state.df.drop(columns=[col])
                        report.append(f"✔ Executed: column '{col}' dropped.")
                    else:  # ENCODE
                        n_levels = state.df[col].nunique(dropna=True)
                        if n_levels > 50:
                            report.append(f"⚠ Not executed: '{col}' has {n_levels} categories (limit 50).")
                            continue
                        state.save_state(f"AI: encode {col}")
                        dummies = pd.get_dummies(state.df[col], prefix=col, drop_first=True, dtype=np.float32)
                        state.df = pd.concat([state.df.drop(columns=[col]), dummies], axis=1)
                        report.append(f"✔ Executed: '{col}' encoded into {dummies.shape[1]} dummy variable(s) (first category = reference).")
                    changed = True
                except Exception as ex:
                    report.append(f"⚠ {cmd} failed: {ex}")
            if changed:
                state.log("AI Copilot modified the dataset: " + " ".join(r for r in report if r.startswith('✔')))
                sync_all_comboboxes()
                report.append("(Use Undo, top bar, to revert.)")
            return clean, report

        def run_ai_task(msg, ui_element):
            asyncio.run(state.ai_agent.ask(msg, ui_element))

    with ui.tab_panels(ui.tabs(), value='workspace').classes('w-full bg-transparent px-4') as main_tabs:
        
        with ui.tab_panel('workspace'):
            with ui.tabs().classes('hidden') as step_tabs:  # navigation via le menu latéral
                t1 = ui.tab('t_data', label='1. Data & Pre-Processing').classes('rounded-xl')
                t2 = ui.tab('t_algo', label='2. Algorithms & Params').classes('rounded-xl')
                t3 = ui.tab('t_compare', label='3. Compare Results').classes('rounded-xl')
                t4 = ui.tab('t_predict', label='4. Predict (New Data)').classes('rounded-xl').on('click', sync_predict_runs)

            with ui.tab_panels(step_tabs, value='t_data').classes('w-full bg-transparent pt-4 overflow-visible') as step_panels:
                
                # STEP 1 : DATA
                with ui.tab_panel('t_data'):
                    with ui.row().classes('w-full gap-6'):
                        with ui.card().classes('w-full md:w-[48%] bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                            ui.label('Dataset Import & Sample Strategy').classes('eco-title mb-2')
                            
                            ui.upload(label='Dataset import', on_upload=import_main_dataset_from_event).classes('w-full rounded-2xl')
                            
                            ui.select(['Train/Test Split', 'K-Fold Cross Validation'], value='Train/Test Split', on_change=lambda e: toggle_split_view(e.value)).classes('w-full mt-4 rounded-xl')
                            with ui.column().classes('w-full') as split_container:
                                state.split_slider = ui.slider(min=50, max=100, value=80).classes('w-full mt-2')
                                ui.label().bind_text_from(state.split_slider, 'value', backward=lambda v: f"Train Ratio: {v}%")
                            with ui.column().classes('w-full hidden') as kfold_container:
                                state.kfold_input = ui.number(label='Number of Folds (K)', value=5, min=2).classes('w-full rounded-xl')
                            state.split_container_ui = split_container
                            state.kfold_container_ui = kfold_container

                            ui.button('Visualize Dataset & Statistics', on_click=view_main_data).classes('bg-blue-600/90 w-full mt-6 rounded-xl py-2 font-bold')

                        with ui.card().classes('w-full md:w-[48%] bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                            ui.label('Advanced Outlier Management').classes('eco-title mb-2')
                            
                            with ui.expansion('Outlier Filtering Options', icon='analytics').classes('w-full bg-slate-950/50 border border-slate-800 rounded-xl mb-3'):
                                state.outlier_select = ui.select([], label='Select Numeric Variable', on_change=on_outlier_variable_select).classes('w-full')
                                state.outlier_stats_area = ui.html('<div class="text-slate-400 font-mono text-xs p-2 bg-slate-950 rounded-xl border border-slate-800/50">Select a variable to view descriptive statistics...</div>').classes('w-full my-2')
                                with ui.row().classes('w-full gap-2'):
                                    state.outlier_min = ui.number(label='Lower Bound').classes('w-[47%]')
                                    state.outlier_max = ui.number(label='Upper Bound').classes('w-[47%]')
                                
                                state.outlier_action = ui.select(
                                    ['Winsorize (Cap extreme values at lower/upper thresholds)', 'Truncate (Remove rows falling outside thresholds)'], 
                                    value='Winsorize (Cap extreme values at lower/upper thresholds)'
                                ).classes('w-full')
                                
                                ui.label('Note: Winsorization caps outliers at fixed thresholds without reducing sample size (N).').classes('text-xs text-slate-400 italic my-1')
                                ui.button('Apply Outlier Filter', on_click=process_outliers).classes('w-full bg-amber-600 rounded-xl mt-2')

                # STEP 2 : ALGORITHMS
                with ui.tab_panel('t_algo'):
                    with ui.card().classes('w-full bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                        ui.label('Algorithm Configuration').classes('eco-title mb-4')
                        
                        with ui.row().classes('w-full gap-4 items-center'):
                            state.algo_choice = ui.select(
                                ['EcoRETINA', 'OLS', 'Lasso', 'Ridge', 'ElasticNet', 'XGBoost', 'Random Forest', 'Neural Network'], 
                                value='EcoRETINA', 
                                on_change=refresh_algo_param_view
                            ).classes('w-1/3 rounded-xl')
                            
                            state.main_target_select = ui.select([], label='Target Variable (Y)').classes('w-1/3 rounded-xl')
                        
                        state.param_options_frame = ui.row().classes('w-full bg-slate-950/50 p-4 rounded-xl border border-slate-800 mt-4')
                        
                        ui.label('Feature Selection (Predictors X)').classes('text-md uppercase tracking-wider font-bold text-slate-400 mt-6 mb-2')
                        
                        with ui.row().classes('w-full gap-4 mt-2 no-wrap'):
                            with ui.column().classes('w-1/2'):
                                ui.label('Continuous Features (X)').classes('text-xs uppercase font-bold text-slate-400 mb-1')
                                with ui.expansion('Select Continuous Variables', icon='analytics').classes('w-full rounded-xl border border-slate-800 bg-slate-950'):
                                    state.cont_scroll_area = ui.scroll_area().classes('h-60 p-2')
                                    with state.cont_scroll_area:
                                        state.cont_checkboxes = {}

                            with ui.column().classes('w-1/2'):
                                ui.label('Dummy Variables (X)').classes('text-xs uppercase font-bold text-slate-400 mb-1')
                                with ui.expansion('Select Dummy Variables', icon='tune').classes('w-full rounded-xl border border-slate-800 bg-slate-950'):
                                    state.dummy_scroll_area = ui.scroll_area().classes('h-60 p-2')
                                    with state.dummy_scroll_area:
                                        state.dummy_checkboxes = {}

                        ui.label('Execution Controls').classes('text-md uppercase tracking-wider font-bold text-slate-400 mt-6 mb-2')
                        
                        with ui.row().classes('w-full items-center bg-slate-950/40 p-4 rounded-xl border border-slate-800/60 gap-4 mt-2'):
                            state.btn_run = ui.button(
                                'Run model pipeline', icon='play_arrow',
                                on_click=lambda: trigger_pipeline_execution()
                            ).classes('bg-emerald-600 hover:bg-emerald-700 text-white font-black text-md px-6 py-2 rounded-xl shadow-lg shadow-emerald-500/10 transition-all')
                            
                            state.algo_status_lbl = ui.label('System Ready. Waiting for execution...').classes('text-sm text-slate-400 font-mono flex-grow italic')
                            
                            state.btn_stop = ui.button(
                                'Stop', icon='stop', color='negative',
                                on_click=request_stop
                            ).classes('bg-red-600/20 hover:bg-red-600 text-red-400 hover:text-white rounded-xl font-bold px-4 transition-all')
                            
                            state.btn_stop.disable()

                # STEP 3 : COMPARE
                
                with ui.tab_panel('t_compare'):
                    state.kpi = {}
                    with ui.element('div').classes('w-full grid gap-4 mb-4').style('grid-template-columns: repeat(auto-fit, minmax(200px, 1fr))'):
                        for _key, _label in [('r2', 'Best R² (test)'), ('mape', 'Lowest MAPE (test)'),
                                             ('co2', 'Total emissions'), ('mem', 'Runs in memory')]:
                            with ui.card().classes('bg-slate-900 border border-slate-800 rounded-xl p-5 gap-1 shadow-none'):
                                ui.label(_label).classes('text-xs text-slate-400')
                                _v = ui.label('–').classes('eco-kpi-value')
                                _s = ui.label('no run yet').classes('text-xs text-slate-400')
                                state.kpi[_key] = (_v, _s)
                    with ui.card().classes('w-full bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                        ui.label('Global Comparative Benchmark').classes('eco-title mb-1')

                        state.compare_table_ui = ui.table(
                            columns=[
                                {'name': 'run', 'label': 'Run ID', 'field': 'run', 'align': 'center'},
                                {'name': 'algo', 'label': 'Algorithm', 'field': 'algo', 'align': 'center'},
                                {'name': 'r2_tr', 'label': 'R² Train', 'field': 'r2_tr', 'align': 'center'},
                                {'name': 'mape_tr', 'label': 'MAPE Train', 'field': 'mape_tr', 'align': 'center'},
                                {'name': 'r2_te', 'label': 'R² Test', 'field': 'r2_te', 'align': 'center'},
                                {'name': 'rmse_te', 'label': 'RMSE Test', 'field': 'rmse_te', 'align': 'center'},
                                {'name': 'mape_te', 'label': 'MAPE Test', 'field': 'mape_te', 'align': 'center'},
                                {'name': 'co2', 'label': 'Carbon (kgCO2eq)', 'field': 'co2', 'align': 'center'},
                                {'name': 'action', 'label': 'Report', 'field': 'action', 'align': 'center'},
                            ], rows=[]
                        ).classes('w-full bg-slate-950 text-white rounded-xl overflow-hidden border border-slate-800')

                        state.compare_table_ui.add_slot(
                            'body-cell-action',
                            r'''
                            <q-td :props="props">
                                <span v-if="props.row.in_memory === false" class="text-slate-500 text-xs italic">not in memory</span>
                                <q-btn v-else
                                    dense 
                                    size="sm" 
                                    class="bg-emerald-600 text-white font-bold px-3 py-1 rounded-lg hover:bg-emerald-500"
                                    icon="analytics" 
                                    label="View Report" 
                                    @click="$parent.$emit('open_report', props.row.run)"
                                />
                            </q-td>
                            '''
                        )

                        def on_open_report(e):
                            raw_id = str(e.args) if not isinstance(e.args, str) else e.args
                            clean_id = raw_id.replace('⭐', '').replace('★', '').strip("[]'\" ")
                            if clean_id in state.run_history:
                                show_summary_dialog(clean_id, state)
                            else:
                                ui.notify(f"Run {clean_id} not found.", type='warning')

                        state.compare_table_ui.on('open_report', on_open_report)

                        with ui.row().classes('w-full justify-between mt-6'):
                            ui.button('Clear Table', icon='delete_sweep', color='negative', on_click=clear_all_runs).props('outline').classes('rounded-xl')
                            with ui.row().classes('gap-2'):
                                ui.button('Export All Residuals (CSV)', icon='download', on_click=export_all_residuals).classes('bg-indigo-600 rounded-xl font-bold')
                                ui.button('Export Comparison CSV', on_click=export_comparison_matrix).classes('bg-emerald-600 rounded-xl font-bold')
                                # STEP 4 : PREDICT
                with ui.tab_panel('t_predict'):
                    with ui.card().classes('w-full bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                        ui.label('Prediction on New Dataset').classes('eco-title mb-4')

                        with ui.expansion('How to use the predict engine & format requirements', icon='help_outline').classes('w-full bg-slate-950/50 border border-slate-800 rounded-xl mb-4 text-slate-300'):
                            ui.markdown('''
1. **Upload Target Data**: The new CSV dataset must contain the same raw explanatory column names ($X$) that were used during model training. Missing values will automatically be filled with zeroes.
2. **Select Saved Model**: Choose an active run from the dropdown list.
3. **Execute & Export**: Click **Run Prediction** to append a new column named `Predicted_<Target>_<RunID>` to your dataset, then view or export the enriched CSV.
                            ''')


                        with ui.row().classes('w-full gap-6'):
                            with ui.card().classes('w-[48%] bg-slate-950/40 p-4 rounded-xl border border-slate-800'):
                                ui.label('1. Load New Dataset').classes('text-sm font-bold text-slate-300 mb-2')
                                ui.upload(label='Browse New Dataset', on_upload=import_predict_dataset_from_event).classes('w-full rounded-xl')
                                state.predict_file_lbl = ui.label('No prediction file loaded').classes('text-slate-400 font-mono text-xs mt-2')
                            
                            with ui.card().classes('w-[48%] bg-slate-950/40 p-4 rounded-xl border border-slate-800'):
                                ui.label('2. Select Trained Model').classes('text-sm font-bold text-slate-300 mb-2')
                                state.predict_run_select = ui.select([], label='Choose a model').classes('w-full rounded-xl')
                                ui.button('Apply Model', on_click=sync_predict_runs).classes('w-full bg-slate-800 rounded-xl text-xs mt-2')

                        with ui.row().classes('w-full justify-between items-center mt-6 border-t border-slate-800 pt-4'):
                            with ui.row().classes('gap-3'):
                                ui.button('Run Prediction', icon='play_arrow', on_click=execute_inference_process).classes('bg-emerald-600 rounded-xl font-bold')
                                ui.button('Visualize Results', on_click=view_predict_data).classes('bg-blue-600 rounded-xl')
                            ui.button('Export Prediction to CSV', on_click=export_predicted_csv).classes('bg-indigo-600 rounded-xl')

        # LOGS & DOCS
        with ui.tab_panel('logs'):
            with ui.card().classes('w-full bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl'):
                ui.label('System Activity Log').classes('eco-title mb-4')
                state.logs_area = ui.html().classes('font-mono text-xs bg-black p-4 rounded-xl w-full h-96 overflow-y-scroll text-green-400 border border-slate-800')
                state.logs_area.content = "<br>".join(state.logs)

        with ui.tab_panel('tutorial'):
            with ui.card().classes('w-full bg-slate-900/60 border border-slate-800 p-6 rounded-2xl shadow-xl text-white'):
                with ui.row().classes('w-full items-center justify-between gap-4 pb-3 border-b border-slate-800'):
                    ui.label('Eco-RETINA Cloud – User Manual').classes('eco-title text-xl')
                    state.manual_select = ui.select(
                        {i: f"{i + 1}. {t}" for i, (t, _) in enumerate(MANUAL_CHAPTERS)},
                        value=0, label='Chapter', on_change=lambda e: show_manual_chapter(e.value)
                    ).classes('w-72 rounded-xl')
                state.manual_view = ui.column().classes('w-full manual-content mt-2')
                with ui.row().classes('w-full justify-between mt-4 pt-3 border-t border-slate-800'):
                    state.manual_prev_btn = ui.button('Previous', icon='chevron_left', on_click=lambda: show_manual_chapter(state.manual_idx - 1)).props('flat no-caps color=white').classes('rounded-xl')
                    state.manual_next_btn = ui.button('Next', on_click=lambda: show_manual_chapter(state.manual_idx + 1)).props('flat no-caps color=white icon-right=chevron_right').classes('rounded-xl')
            show_manual_chapter(0)

    # Restauration automatique de session si disponible
    saved = app.storage.user.get('saved_runs', [])
    if saved and not state.compare_table_ui.rows:
        for s in saved:
            m = s.get('metrics', {})
            state.compare_table_ui.add_rows([{
                'run': s.get('run_id'),
                'algo': s.get('algo'),
                'r2_tr': _fmt_num(m.get('r2_tr'), '.4f'),
                'mape_tr': fmt_pct(m.get('mape_tr')),
                'r2_te': _fmt_num(m.get('r2_te'), '.4f'),
                'rmse_te': _fmt_num(m.get('rmse_te'), '.4f'),
                'mape_te': fmt_pct(m.get('mape_te')),
                'co2': f"{m.get('emissions') or 0:.6f}" if (m.get('emissions') or 0) > 0 else "N/A",
                'in_memory': False,
            }])

    refresh_algo_param_view()
    main_tabs.on_value_change(refresh_nav)
    step_panels.on_value_change(refresh_nav)
    refresh_nav()
    refresh_kpis()
    
    def animate_moving_star():
        if not state.compare_table_ui.rows:
            return
            
        star_icon = "⭐" if state.star_phase % 2 == 0 else "★"
        state.star_phase += 1
        
        best_r2 = -float('inf')
        best_row_idx = -1
        
        for idx, row in enumerate(state.compare_table_ui.rows):
            try:
                r2_val = float(str(row['r2_te']).replace('⭐', '').replace('★', '').strip())
                if r2_val > best_r2:
                    best_r2 = r2_val
                    best_row_idx = idx
            except ValueError:
                pass
                
        if best_row_idx != -1:
            for idx, row in enumerate(state.compare_table_ui.rows):
                clean_r2 = str(row['r2_te']).replace('⭐', '').replace('★', '').strip()
                if idx == best_row_idx:
                    row['r2_te'] = f"{clean_r2} {star_icon}"
                else:
                    row['r2_te'] = clean_r2
            state.compare_table_ui.update()

    # ui.timer(0.7, animate_moving_star)

# ==========================================
# 5. DÉMARRAGE DU SERVEUR SUR RENDER
# ==========================================
# Secret de signature des sessions : à définir dans les variables d'environnement Render (STORAGE_SECRET).
# À défaut, un secret aléatoire est généré à chaque démarrage (les sessions sont alors perdues au redémarrage).
STORAGE_SECRET = os.environ.get('STORAGE_SECRET')
if not STORAGE_SECRET:
    import secrets
    STORAGE_SECRET = secrets.token_urlsafe(32)
    print("[WARNING] STORAGE_SECRET is not set: using a random secret for this process.")

ui.run(
    port=int(os.environ.get('PORT', 8080)), 
    title="EcoRETINA Intelligence", 
    reload=False,
    storage_secret=STORAGE_SECRET
)
