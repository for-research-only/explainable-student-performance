"""
Evaluate Predictive Model Performance at Given Prefix Lengths
=============================================================

This script loads a trained GRU model and the corresponding dataset splits,
then computes accuracy, precision, recall, specificity, F1-score, and ROC-AUC
at each specified prefix length. In this merged version, at-risk students
(Fail, label 0) are treated as the positive class for precision, recall, and
F1-score. Specificity is computed as correct identification of non-at-risk
students (Pass, label 1). The results are printed as a table, saved to a CSV
file, and optionally visualised as charts.

Use ``--dataset`` to select which split(s) to evaluate:
  train, valid, test (default), or all (train + valid + test).

An accuracy curve with Gompertz-style curve fitting (1 - a*exp(-b*x)) can be
generated via ``--plot_accuracy_curve``.

Use ``--plot_metric_curve`` together with ``--thresholds`` to compare how a
specific metric (e.g. specificity) varies across prefix lengths at different
decision thresholds — useful for threshold tuning in an intervention context.

Usage Examples:
    # Evaluate on test set (default) at all prefix lengths:
    python eval_metrics_by_prefix.py --model_timestamp _2025_06_08_23_28_48.761485

    # Evaluate all splits with accuracy curve:
    python eval_metrics_by_prefix.py --model_timestamp _2025_02_06_23_58_49.992344 --dataset all --plot_accuracy_curve

    # Compare specificity across thresholds on test data:
    python eval_metrics_by_prefix.py --model_timestamp _2025_02_06_23_58_49.992344 --plot_metric_curve specificity --thresholds 0.5,0.55,0.6,0.65,0.7

    # Same, but on all splits:
    python eval_metrics_by_prefix.py --model_timestamp _2025_02_06_23_58_49.992344 --dataset all --plot_metric_curve specificity --thresholds 0.5,0.55,0.6,0.65,0.7
"""

import argparse
import base64
import glob
import os
import shutil
import subprocess
import sys
import functools

import numpy as np
import pandas as pd
import torch
from packaging import version
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that project modules can be
# imported regardless of the working directory from which this script is run.
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import GLOBAL_RANDOM_SEED
from mydatasets import Datasets
from utils import load_model_torch

# ---------------------------------------------------------------------------
# Register the RNN class under __main__ so torch.load can deserialise models
# that were saved from rnn_torch.py (where RNN lived in __main__).
# ---------------------------------------------------------------------------
from rnn_torch import RNN  # noqa: F401
import __main__ as _main_module
_main_module.RNN = RNN

# ---------------------------------------------------------------------------
# Handle PyTorch >= 2.6 serialisation safety
# ---------------------------------------------------------------------------
if version.parse(torch.__version__) >= version.parse("2.6"):
    torch.load = functools.partial(torch.load, weights_only=False)

# ---------------------------------------------------------------------------
# Valid metric names (used for --plot_metric_curve validation)
# ---------------------------------------------------------------------------
VALID_METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
METRIC_DISPLAY_NAMES = {
    "accuracy": "Accuracy",
    "precision": "Precision for Fail",
    "recall": "Recall for Fail",
    "specificity": "Specificity",
    "f1": "F1-Score for Fail",
    "roc_auc": "ROC-AUC",
}

# ---------------------------------------------------------------------------
# Output-format support
#
# The script can emit each plot in multiple formats so downstream consumers
# (manuscript figures, web viewers, etc.) can pick what they need.
#   - HTML is browser-responsive (chart resizes with the window) and ideal
#     for interactive inspection.
#   - PNG/SVG/PDF are rendered via Kaleido.
#   - EPS is produced by converting the PDF through pdftops (poppler-utils)
#     or ghostscript, because Kaleido v1 removed direct EPS support.
# ---------------------------------------------------------------------------
SUPPORTED_FORMATS = ("html", "png", "svg", "pdf", "eps")


# ---------------------------------------------------------------------------
# Publication-quality font sizing
#
# Plotly's defaults (title 17 px, axis 14 px, tick 12 px, legend 13 px) are
# tuned for interactive dashboards on large monitors.  Figures destined for
# print suffer under these defaults: a 3.5-inch single-column figure at
# ~200 DPI squeezes 12-px text down to about 6 pt on paper, which is at the
# edge of legibility.  Most journals recommend 7-10 pt figure text.
#
# Rough conversion at 200 DPI print: 1 printed point ≈ 2.8 screen pixels.
# So 9-pt printed text needs about 25 screen pixels; 7 pt needs about 20.
# The defaults below are sized with that conversion in mind.
# ---------------------------------------------------------------------------
DEFAULT_FONT_SIZES = {
    "title": 24,        # ≈ 9 pt when printed at 200 DPI
    "axis_label": 20,   # ≈ 7 pt
    "tick": 18,         # ≈ 6.5 pt
    "legend": 18,       # ≈ 6.5 pt
}

# Legend placement presets.  Each preset maps to Plotly's legend anchor
# and paper-coordinate position, plus a minimum outer margin when the
# legend sits outside the plotting area.
LEGEND_POSITION_CHOICES = [
    "bottom-inbound",
    "bottom-outbound",
    "top-inbound",
    "top-outbound",
    "upper-right-inbound",
    "upper-right-outbound",
    "upper-left-inbound",
    "upper-left-outbound",
]

LEGEND_POSITION_DEFAULT = "bottom-outbound"
CURRENT_LEGEND_POSITION = LEGEND_POSITION_DEFAULT

LEGEND_POSITION_PRESETS = {
    "bottom-inbound": {
        "legend": dict(orientation="h", yanchor="bottom", y=0.01,
                       xanchor="center", x=0.5),
        "margin": dict(b=60),
    },
    "bottom-outbound": {
        "legend": dict(orientation="h", yanchor="top", y=-0.18,
                       xanchor="center", x=0.5),
        "margin": dict(b=110),
    },
    "top-inbound": {
        "legend": dict(orientation="h", yanchor="top", y=0.99,
                       xanchor="center", x=0.5),
        "margin": dict(t=70),
    },
    "top-outbound": {
        "legend": dict(orientation="h", yanchor="bottom", y=1.02,
                       xanchor="center", x=0.5),
        "margin": dict(t=95),
    },
    "upper-right-inbound": {
        "legend": dict(orientation="v", yanchor="top", y=0.99,
                       xanchor="right", x=0.99),
        "margin": dict(r=40),
    },
    "upper-right-outbound": {
        "legend": dict(orientation="v", yanchor="top", y=1.0,
                       xanchor="left", x=1.02),
        "margin": dict(r=180),
    },
    "upper-left-inbound": {
        "legend": dict(orientation="v", yanchor="top", y=0.99,
                       xanchor="left", x=0.01),
        "margin": dict(l=40),
    },
    "upper-left-outbound": {
        "legend": dict(orientation="v", yanchor="top", y=1.0,
                       xanchor="right", x=-0.02),
        "margin": dict(l=180),
    },
}


def _apply_fonts(fig, font_sizes=None):
    """Apply consistent publication-sized fonts to all text on a Plotly figure.

    This helper is called once per figure, just before saving.  It sets
    the title, axis-title, tick-label, legend body, and legend-title font
    sizes in one pass, overriding whatever defaults the figure was built
    with.  Centralising the font logic here guarantees that every plot
    the script produces shares the same typography — a small but visible
    detail reviewers notice when figures look inconsistent.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Modified in place.
    font_sizes : dict or None
        Optional overrides, with any of the keys:
        'title', 'axis_label', 'tick', 'legend'.  Missing keys fall back
        to DEFAULT_FONT_SIZES.
    """
    sizes = dict(DEFAULT_FONT_SIZES)
    if font_sizes:
        sizes.update(font_sizes)

    # The ``<group>_font_size`` shortcut sets the nested
    # ``<group>.font.size`` attribute without replacing the rest of the
    # group's configuration — so pre-existing settings such as legend
    # orientation or legend-title text are preserved.
    fig.update_layout(
        title_font_size=sizes["title"],
        legend_font_size=sizes["legend"],
        legend_title_font_size=sizes["legend"],
    )
    fig.update_xaxes(
        title_font_size=sizes["axis_label"],
        tickfont_size=sizes["tick"],
    )
    fig.update_yaxes(
        title_font_size=sizes["axis_label"],
        tickfont_size=sizes["tick"],
    )


def _place_legend(fig, position=None):
    """Apply a named legend placement preset to a Plotly figure."""
    if position is None:
        position = CURRENT_LEGEND_POSITION

    preset = LEGEND_POSITION_PRESETS.get(
        position, LEGEND_POSITION_PRESETS[LEGEND_POSITION_DEFAULT]
    )

    current_margin = getattr(fig.layout, "margin", None)
    existing = {"l": 0, "r": 0, "t": 0, "b": 0}
    if current_margin is not None:
        for key in existing:
            value = getattr(current_margin, key, None)
            if value is not None:
                existing[key] = value

    requested = preset.get("margin", {})
    merged_margin = {
        key: max(existing[key] or 0, requested.get(key, 0))
        for key in existing
    }

    fig.update_layout(legend=preset["legend"], margin=merged_margin)


def _convert_pdf_to_eps(pdf_path, eps_path):
    """Convert a PDF to EPS using an available system tool.

    Kaleido v1 no longer writes EPS directly, so when the user requests
    EPS we first render a PDF (which Kaleido does support) and then
    convert it.  We try ``pdftops -eps`` first because it is available
    on nearly every Linux distribution (via ``poppler-utils``) and on
    macOS (via Homebrew's poppler).  ``ghostscript`` is the fallback.

    Returns
    -------
    bool
        True if an EPS file was written successfully, False otherwise.
    """
    # 1) Try poppler's pdftops.  Produces EPSF-3.0 conformant output —
    # what most academic journals expect.
    pdftops = shutil.which("pdftops")
    if pdftops is not None:
        try:
            subprocess.run(
                [pdftops, "-eps", pdf_path, eps_path],
                check=True, capture_output=True, text=True,
            )
            return True
        except subprocess.CalledProcessError as exc:
            print(f"[WARN] pdftops failed: {exc.stderr.strip() or exc}")

    # 2) Fall back to ghostscript's eps2write device.  The binary is named
    # ``gs`` on Linux/macOS but ``gswin64c.exe`` or ``gswin32c.exe`` on
    # Windows, so we look for all three before giving up.
    gs = (shutil.which("gs")
          or shutil.which("gswin64c")
          or shutil.which("gswin32c"))
    if gs is not None:
        try:
            subprocess.run(
                [gs, "-q", "-dBATCH", "-dNOPAUSE",
                 "-sDEVICE=eps2write",
                 f"-sOutputFile={eps_path}", pdf_path],
                check=True, capture_output=True, text=True,
            )
            return True
        except subprocess.CalledProcessError as exc:
            print(f"[WARN] ghostscript failed: {exc.stderr.strip() or exc}")

    return False


# ---------------------------------------------------------------------------
# Custom download-button injector for the HTML output
#
# Plotly's default modebar has a single "Download plot as PNG" button.  We
# want the viewer to be able to pick from PNG, SVG, PDF, or EPS instead.
# The browser's own graphics stack can only render PNG and SVG live, so for
# PDF and EPS we embed the already-rendered files as base64 strings inside
# the HTML and decode them into a download on click.  The script below,
# injected before </body>, replaces the default button with four custom
# ones and handles the click routing.
# ---------------------------------------------------------------------------
_CUSTOM_DOWNLOAD_JS_TEMPLATE = r"""
(function() {
    // Placeholders substituted by Python at HTML-write time.
    var BASENAME = '__PLOTLY_BASENAME__';
    var PDF_B64  = '__PLOTLY_PDF_B64__';
    var EPS_B64  = '__PLOTLY_EPS_B64__';

    var MIMES = {
        pdf: 'application/pdf',
        eps: 'application/postscript'
    };

    // Decode a base64 string into a Blob of the given MIME type.
    function b64ToBlob(b64, mime) {
        var bytes = atob(b64);
        var arr = new Uint8Array(bytes.length);
        for (var i = 0; i < bytes.length; i++) arr[i] = bytes.charCodeAt(i);
        return new Blob([arr], {type: mime});
    }

    // Trigger a browser download of a Blob with the given filename.
    function triggerDownload(blob, filename) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(function() { URL.revokeObjectURL(url); }, 100);
    }

    // Download PDF/EPS from the base64 data embedded in this HTML.
    function downloadEmbedded(fmt) {
        var data = (fmt === 'pdf') ? PDF_B64 : EPS_B64;
        if (!data) {
            alert(fmt.toUpperCase() + ' is not available in this file.\n\n' +
                  'Regenerate the HTML with --image_formats including ' + fmt + '.');
            return;
        }
        triggerDownload(b64ToBlob(data, MIMES[fmt]), BASENAME + '.' + fmt);
    }

    // PNG and SVG can be rendered live by Plotly.js.
    // We export at the figure's *current on-screen size* so the browser
    // download matches what the user is actually looking at, rather than
    // a hard-coded fallback size.
    function downloadLive(gd, fmt) {
        var rect = gd.getBoundingClientRect();
        Plotly.downloadImage(gd, {
            format: fmt,
            filename: BASENAME,
            width: Math.round(rect.width),
            height: Math.round(rect.height),
            scale: 2
        });
    }

    // Build a modebar-styled button.  We reuse Plotly's CSS class so the
    // button inherits hover behaviour and sits naturally next to any
    // remaining default icons (zoom, pan, reset, etc.).
    function makeBtn(label, title, onClick) {
        var btn = document.createElement('a');
        btn.className = 'modebar-btn';
        btn.setAttribute('data-title', title);
        btn.setAttribute('rel', 'tooltip');
        btn.setAttribute('title', title);
        btn.style.cssText =
            'cursor:pointer;padding:3px 6px;font-size:11px;' +
            'font-weight:700;font-family:"Open Sans",sans-serif;' +
            'color:rgba(68,68,68,0.75);vertical-align:middle;';
        btn.textContent = label;
        btn.onmouseover = function() {
            btn.style.color = 'rgba(68,68,68,1)';
        };
        btn.onmouseout = function() {
            btn.style.color = 'rgba(68,68,68,0.75)';
        };
        btn.onclick = function(e) {
            e.preventDefault();
            onClick();
        };
        return btn;
    }

    function install(gd) {
        var modebar = gd.querySelector('.modebar');
        if (!modebar) return false;

        // Remove Plotly's default "Download plot as a PNG" button.  Its
        // data-title always contains the word "ownload" (case may vary
        // across Plotly versions, so we match case-insensitively).
        var defaults = modebar.querySelectorAll('[data-title]');
        for (var i = 0; i < defaults.length; i++) {
            var t = defaults[i].getAttribute('data-title') || '';
            if (t.toLowerCase().indexOf('download') !== -1) {
                var parent = defaults[i].parentElement;
                if (parent) parent.removeChild(defaults[i]);
            }
        }

        // Add our four buttons as a new modebar group.
        var group = document.createElement('div');
        group.className = 'modebar-group';

        group.appendChild(makeBtn('PNG', 'Download plot as PNG',
            function() { downloadLive(gd, 'png'); }));
        group.appendChild(makeBtn('SVG', 'Download plot as SVG',
            function() { downloadLive(gd, 'svg'); }));
        group.appendChild(makeBtn('PDF', 'Download plot as PDF',
            function() { downloadEmbedded('pdf'); }));
        group.appendChild(makeBtn('EPS', 'Download plot as EPS',
            function() { downloadEmbedded('eps'); }));

        // Put our group at the front of the modebar, where the original
        // download button used to live.
        modebar.insertBefore(group, modebar.firstChild);
        return true;
    }

    // The modebar is only materialised after Plotly finishes rendering,
    // which may be slightly after DOMContentLoaded.  Poll until it exists.
    function tryInstall() {
        var gd = document.querySelector('.plotly-graph-div');
        if (gd && gd._fullLayout && gd.querySelector('.modebar')) {
            install(gd);
        } else {
            setTimeout(tryInstall, 100);
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', tryInstall);
    } else {
        tryInstall();
    }
})();
"""


def _inject_custom_download_buttons(html_path, basename, pdf_b64, eps_b64):
    """Post-process a Plotly HTML file to install custom download buttons.

    The script we inject:
      - waits for Plotly to render,
      - removes the default "Download as PNG" modebar button, and
      - inserts four new buttons (PNG, SVG, PDF, EPS).

    PNG and SVG are rendered live by the browser via Plotly.downloadImage.
    PDF and EPS come from the base64 strings embedded in ``pdf_b64`` and
    ``eps_b64`` — decoded client-side into Blobs and saved via a synthetic
    <a download> click.  If a given format is an empty string (because the
    user did not request it, or its server-side rendering failed), the
    button is still present but clicking it shows an actionable message
    telling the user how to regenerate with that format enabled.

    Parameters
    ----------
    html_path : str
        Path to the HTML file produced by fig.write_html.
    basename : str
        File stem used as the downloaded file's name (e.g. "curve_test"
        makes downloads land at "curve_test.pdf").
    pdf_b64, eps_b64 : str
        Base64-encoded contents of the PDF and EPS files, or "" if the
        format is unavailable.
    """
    # Render the JS template.  Using str.replace (not str.format) avoids
    # having to escape every curly brace inside the JavaScript.
    script = (
        _CUSTOM_DOWNLOAD_JS_TEMPLATE
        .replace("__PLOTLY_BASENAME__", basename)
        .replace("__PLOTLY_PDF_B64__", pdf_b64)
        .replace("__PLOTLY_EPS_B64__", eps_b64)
    )

    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    injection = f"<script>{script}</script>\n"

    # Insert right before </body>.  If </body> is absent for any reason
    # (some Plotly versions use </BODY> or omit it), append instead.
    if "</body>" in html:
        html = html.replace("</body>", injection + "</body>")
    elif "</BODY>" in html:
        html = html.replace("</BODY>", injection + "</BODY>")
    else:
        html = html + "\n" + injection

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def save_figure(fig, save_path, formats=SUPPORTED_FORMATS, label="plot",
                static_width=None, static_height=None):
    """Save a Plotly figure in one or more formats.

    The ``save_path`` is treated as a base path: its extension is stripped
    and each requested format is written with its own extension.  So
    ``save_path="foo/bar.png"`` with ``formats=("html","png","pdf")``
    produces ``foo/bar.html``, ``foo/bar.png`` and ``foo/bar.pdf``.

    HTML output is made responsive (the chart follows the browser window
    when it resizes) and gets custom modebar buttons for PNG/SVG/PDF/EPS
    download.  PNG/SVG are exported from the current on-screen figure size
    in the browser; PDF/EPS are pre-rendered during the Python save step
    and embedded into the HTML for later download.  Static images are
    rendered at their ``static_width`` by ``static_height`` if given, or
    at Kaleido's default dimensions otherwise.  EPS, which Kaleido v1
    cannot emit, is produced by converting the PDF output with an external
    tool.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        The figure to save.
    save_path : str
        Any path; the extension is stripped and replaced per format.
    formats : iterable of str
        Any subset of SUPPORTED_FORMATS.
    label : str
        Human-readable name used only in log messages.
    static_width, static_height : int or None
        Dimensions in pixels for the static (non-HTML) outputs.  Pass
        equal values for plots that must remain square on disk, such as
        the specificity-vs-recall frontier.
    """
    base, _ = os.path.splitext(save_path)

    # Keep the legend at the bottom across both the browser view and the
    # static exports so all output formats share the same visual layout.
    _place_legend(fig)

    # Shared kwargs for every Kaleido call
    img_kwargs = {"engine": "kaleido"}
    if static_width is not None:
        img_kwargs["width"] = static_width
    if static_height is not None:
        img_kwargs["height"] = static_height

    # EPS depends on PDF.  If EPS was requested but PDF was not, we still
    # need to produce a PDF temporarily, then delete it afterwards.
    want_eps = "eps" in formats
    want_pdf = "pdf" in formats
    temp_pdf_path = None

    # Traversal order: produce all the static images FIRST so that PDF and
    # EPS files already exist on disk by the time we write the HTML.  The
    # HTML step then reads those bytes and embeds them as base64, letting
    # the in-browser download buttons serve every format without re-running
    # the Python script.
    static_order = [f for f in ("png", "svg", "pdf", "eps") if f in formats]

    for fmt in static_order:
        out_path = f"{base}.{fmt}"
        try:
            if fmt == "eps":
                # Produce (or reuse) a PDF, then convert it.
                if want_pdf:
                    pdf_source = f"{base}.pdf"
                else:
                    temp_pdf_path = f"{base}.__tmp__.pdf"
                    pdf_source = temp_pdf_path
                    fig.write_image(pdf_source, format="pdf", **img_kwargs)

                # Guard: if the PDF wasn't produced (e.g. kaleido failed
                # upstream because Chrome is missing), skip EPS with a clear
                # message rather than a confusing pdftops "file not found".
                if not os.path.exists(pdf_source):
                    raise RuntimeError(
                        "PDF source missing — EPS needs a PDF to convert "
                        "from.  Fix the PDF export first (usually by "
                        "installing Chrome: plotly_get_chrome)."
                    )

                ok = _convert_pdf_to_eps(pdf_source, out_path)
                if not ok:
                    raise RuntimeError(
                        "EPS conversion failed.  Install poppler-utils "
                        "(provides pdftops) or ghostscript (provides gs)."
                    )
            else:
                # png, svg, pdf go through Kaleido directly.
                fig.write_image(out_path, format=fmt, **img_kwargs)

            print(f"[INFO] {label} ({fmt.upper()}) saved to {out_path}")
        except Exception as exc:
            print(
                f"[WARN] Could not save {label} as {fmt.upper()}: {exc}"
            )

    # --- HTML comes last -------------------------------------------------
    # We read whatever PDF/EPS files ended up on disk (they may be absent
    # if the user did not request them, or if Kaleido failed).  Present
    # formats are embedded as base64 and become downloadable from the
    # browser's modebar; absent formats surface a clear error message
    # when the viewer clicks their button.
    if "html" in formats:
        out_path = f"{base}.html"
        try:
            fig.write_html(
                out_path,
                config={
                    "responsive": True,
                    "displayModeBar": True,
                    "displaylogo": False,
                },
            )

            def _read_b64(path):
                if not os.path.exists(path):
                    return ""
                with open(path, "rb") as f:
                    return base64.b64encode(f.read()).decode("ascii")

            _inject_custom_download_buttons(
                html_path=out_path,
                basename=os.path.basename(base),
                pdf_b64=_read_b64(f"{base}.pdf"),
                eps_b64=_read_b64(f"{base}.eps"),
            )
            print(f"[INFO] {label} (HTML) saved to {out_path}")
        except Exception as exc:
            print(
                f"[WARN] Could not save {label} as HTML: {exc}"
            )

    # Clean up the throwaway PDF if we created one only to satisfy EPS.
    if temp_pdf_path is not None and os.path.exists(temp_pdf_path):
        try:
            os.remove(temp_pdf_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Helper: load one model from a timestamped model folder
# ---------------------------------------------------------------------------
def load_single_model(model_timestamp, folder_path="models/"):
    """Load a single saved model file from the timestamped directory."""
    ts = model_timestamp if model_timestamp.startswith("_") else f"_{model_timestamp}"
    model_dir = os.path.join(folder_path, "rnn", ts)

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}\n"
            f"Check that --model_timestamp is correct and that models exist "
            f"under '{folder_path}'."
        )

    file_pattern = os.path.join(model_dir, "*")
    files = [f for f in glob.glob(file_pattern) if not os.path.isdir(f)]

    if not files:
        raise FileNotFoundError(
            f"No model files found in: {model_dir}\n"
            f"Directory exists but contains no files."
        )

    files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
    model_path = files[0]
    print(f"  Loading model from: {model_path}")
    model = load_model_torch(model_path)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Helper: load dataset splits
# ---------------------------------------------------------------------------
def load_data(years="2021-2022", feature_group="all"):
    """Return a dict of all available dataset splits and the feature header."""
    datasets, header, _ = Datasets._load_saved_datasets_by_years(
        years=years,
        random_seed=GLOBAL_RANDOM_SEED,
        feature_group=feature_group,
    )
    rnn_data = datasets[years]["original"]["rnn"]

    splits = {
        "train": (rnn_data["X_train"], rnn_data["y_train"]),
        "test":  (rnn_data["X_test"],  rnn_data["y_test"]),
    }

    if "X_validation" in rnn_data and rnn_data["X_validation"] is not None:
        splits["valid"] = (rnn_data["X_validation"], rnn_data["y_validation"])
    else:
        splits["valid"] = None

    return splits, header


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------
def evaluate_at_prefix_lengths(model, X, y, prefix_lengths, threshold=0.5):
    """Compute accuracy, precision, recall, specificity, F1, and ROC-AUC
    for each prefix length."""
    records = []

    for k in prefix_lengths:
        with torch.no_grad():
            preds_tensor, probs_tensor, _ = model.pred_prob_logits(
                X, length=k, threshold=threshold
            )

        y_pred = preds_tensor.cpu().numpy().squeeze()
        y_prob = probs_tensor.cpu().numpy().squeeze()

        acc  = accuracy_score(y, y_pred)

        # Fail (label 0) is treated as the positive class for precision,
        # recall, and F1-score.
        prec = precision_score(y, y_pred, pos_label=0, zero_division=0)
        rec  = recall_score(y, y_pred, pos_label=0, zero_division=0)
        f1   = f1_score(y, y_pred, pos_label=0, zero_division=0)

        # Specificity is recall of the negative class. Under the
        # Fail-positive convention, the negative class is Pass (label 1).
        spec = recall_score(y, y_pred, pos_label=1, zero_division=0)

        try:
            auc = roc_auc_score(y, y_prob)
        except ValueError:
            auc = float("nan")

        records.append({
            "prefix_length": k,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "specificity": spec,
            "f1": f1,
            "roc_auc": auc,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plot: all metrics line chart (single threshold)
# ---------------------------------------------------------------------------
def plot_metrics(df, title_suffix="", save_path=None,
                 formats=SUPPORTED_FORMATS, font_sizes=None,
                 show_title=True):
    """Create a line chart of all metrics vs. prefix length."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[INFO] Plotly is not installed — skipping visualisation.")
        return

    fig = go.Figure()
    for col in VALID_METRICS:
        fig.add_trace(go.Scatter(
            x=df["prefix_length"], y=df[col],
            mode="lines+markers", name=METRIC_DISPLAY_NAMES[col],
        ))

    # Title is built conditionally: when the caller passes show_title=False
    # (typically via the --no_titles CLI flag), we hand Plotly an empty
    # string, which renders as no title at all and lets the plot area
    # expand into the freed-up top margin.
    title_text = (f"Model Performance by Prefix Length{title_suffix}"
                  if show_title else "")
    fig.update_layout(
        title=title_text,
        xaxis_title="Prefix Length (Number of Assessments)",
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        legend_title="Metric",
        template="plotly_white",
    )

    _apply_fonts(fig, font_sizes)

    if save_path is not None:
        save_figure(fig, save_path, formats=formats, label="Metrics plot")
    else:
        _place_legend(fig)
        fig.show()


# ---------------------------------------------------------------------------
# Plot: accuracy curve with Gompertz-style curve fitting
# ---------------------------------------------------------------------------
def plot_accuracy_curve(accuracy_data, prefix_lengths, threshold,
                        raw_data_style="lines", gompertz_fit=True,
                        save_path=None, formats=SUPPORTED_FORMATS,
                        font_sizes=None, show_title=True):
    """Plot accuracy vs. prefix length, optionally with fitted Gompertz curves."""
    try:
        import plotly.graph_objects as go
        if gompertz_fit:
            from scipy.optimize import curve_fit
    except ImportError as exc:
        print(f"[INFO] Missing dependency ({exc}) — skipping accuracy curve.")
        return

    style_to_plotly_mode = {
        "scatter": "markers", "lines": "lines", "both": "lines+markers",
    }
    plotly_mode = style_to_plotly_mode.get(raw_data_style, "lines")

    def decaying_func(x, a, b):
        return 1 - a * np.exp(-b * x)

    fig = go.Figure()
    x_data = np.array(prefix_lengths, dtype=float)

    for label, accuracies in accuracy_data.items():
        y_data = np.array(accuracies, dtype=float)

        raw_trace_name = f"{label} (data)" if gompertz_fit else label
        fig.add_trace(go.Scatter(
            x=x_data, y=y_data, mode=plotly_mode,
            name=raw_trace_name, marker=dict(size=6),
        ))

        if gompertz_fit:
            try:
                params, _ = curve_fit(
                    decaying_func, x_data, y_data,
                    p0=[1.0, 1.0], maxfev=10000,
                )
                a, b = params
                print(f"[INFO] Fitted Gompertz for {label}: a={a:.4f}, b={b:.4f}")
                x_smooth = np.linspace(x_data.min(), x_data.max(), 500)
                y_smooth = decaying_func(x_smooth, *params)
                fig.add_trace(go.Scatter(
                    x=x_smooth, y=y_smooth, mode="lines",
                    name=f"{label}: a={a:.2f}, b={b:.2f}",
                    line=dict(width=2),
                ))
            except RuntimeError as exc:
                print(f"[WARN] Curve fitting for '{label}' did not converge "
                      f"({exc}).")

    # When show_title is False we suppress the title entirely (Plotly
    # treats an empty string as "no title" and shrinks the top margin).
    # The legend heading, on the other hand, stays — it labels the colour
    # swatches inside the plot, not the plot itself.
    if gompertz_fit:
        title = (f"Accuracy Curve with Gompertz Fit (threshold = {threshold:.2f})"
                 if show_title else "")
        legend_heading = "Fitted Curves"
    else:
        title = (f"Accuracy Curve (threshold = {threshold:.2f})"
                 if show_title else "")
        legend_heading = "Dataset Split"

    max_prefix = int(x_data.max())
    fig.update_layout(
        title=title,
        xaxis_title="Prefix Length (Number of Assessments)",
        yaxis_title="Accuracy",
        xaxis_range=[0, max_prefix + 1],
        yaxis_range=[0.4, 1.0],
        # Legend title text is kept; per-element font sizes are removed
        # because _apply_fonts now governs all typography uniformly.
        legend_title=legend_heading,
        legend=dict(orientation="h",
                    yanchor="bottom", xanchor="center", y=0.02, x=0.5),
        template="plotly_white",
    )

    _apply_fonts(fig, font_sizes)

    if save_path is not None:
        save_figure(fig, save_path, formats=formats, label="Accuracy curve")
    else:
        _place_legend(fig)
        fig.show()


# ---------------------------------------------------------------------------
# Plot: single metric across multiple thresholds
# ---------------------------------------------------------------------------
def plot_metric_curve(metric_name, split_name, prefix_lengths,
                      thresholds, metric_values_by_threshold, save_path=None,
                      formats=SUPPORTED_FORMATS, font_sizes=None,
                      show_title=True):
    """Plot a single metric vs. prefix length with one curve per threshold.

    Parameters
    ----------
    metric_name : str
        The metric column name (e.g. 'specificity').
    split_name : str
        The dataset split name (e.g. 'test') — used in the title.
    prefix_lengths : list[int]
        X-axis values.
    thresholds : list[float]
        Each threshold that was evaluated.
    metric_values_by_threshold : dict[float, list[float]]
        Mapping from threshold to the metric values at each prefix length.
    save_path : str or None
        If given, saved to this path; otherwise shown interactively.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[INFO] Plotly is not installed — skipping metric curve.")
        return

    fig = go.Figure()
    x_data = np.array(prefix_lengths, dtype=float)

    for thr in thresholds:
        y_data = metric_values_by_threshold[thr]
        fig.add_trace(go.Scatter(
            x=x_data, y=y_data,
            mode="lines+markers",
            name=f"threshold = {thr:.2f}",
            marker=dict(size=5),
        ))

    display_name = METRIC_DISPLAY_NAMES.get(metric_name, metric_name)
    title_text = (f"{display_name} by Prefix Length — {split_name} set"
                  if show_title else "")
    fig.update_layout(
        title=title_text,
        xaxis_title="Prefix Length (Number of Assessments)",
        yaxis_title=display_name,
        xaxis_range=[0, int(x_data.max()) + 1],
        yaxis_range=[0, 1.05],
        legend_title="Decision Threshold",
        template="plotly_white",
    )

    _apply_fonts(fig, font_sizes)

    if save_path is not None:
        save_figure(fig, save_path, formats=formats, label="Metric curve")
    else:
        _place_legend(fig)
        fig.show()


# ---------------------------------------------------------------------------
# Plot: specificity vs recall frontier (sweeping thresholds)
# ---------------------------------------------------------------------------
def plot_spec_vs_recall(model, splits, splits_to_eval, prefix_lengths_to_plot,
                        save_path=None, n_thresholds=200,
                        formats=SUPPORTED_FORMATS, font_sizes=None,
                        show_title=True):
    """Plot specificity vs. recall by sweeping decision thresholds.

    For each selected prefix length and dataset split, this function:
      1. Computes predicted probabilities once (threshold-independent).
      2. Sweeps ``n_thresholds`` evenly spaced thresholds from 0.01 to 0.99.
      3. At each threshold, computes recall and specificity from the
         re-thresholded binary predictions.
      4. Plots one curve per prefix length on the specificity (y) vs.
         recall (x) plane.

    The ideal operating point is the top-right corner (specificity = 1,
    recall for Fail = 1). Curves closer to that corner represent prefix
    lengths where the model offers a better trade-off between correctly
    identifying non-at-risk students (specificity) and correctly
    identifying at-risk students (recall for Fail).

    Parameters
    ----------
    model : RNN
        The trained GRU model.
    splits : dict
        Dataset splits from ``load_data``.
    splits_to_eval : list[str]
        Which splits to produce plots for (e.g. ['test'] or
        ['train', 'valid', 'test']).
    prefix_lengths_to_plot : list[int]
        Which prefix lengths to show as separate curves.
    save_path : str or None
        Base path for saving (split name and per-format extensions are
        appended).  If None, plots are shown interactively.
    n_thresholds : int
        Number of threshold values to sweep (default 200).
    formats : iterable of str
        Output formats to produce.  See SUPPORTED_FORMATS.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[INFO] Plotly is not installed — skipping spec-vs-recall plot.")
        return

    thresholds = np.linspace(0.01, 0.99, n_thresholds)

    for split_name in splits_to_eval:
        X_split, y_split = splits[split_name]

        fig = go.Figure()

        for k in prefix_lengths_to_plot:
            # --- Compute probabilities once for this prefix length ----------
            with torch.no_grad():
                _, probs_tensor, _ = model.pred_prob_logits(
                    X_split, length=k, threshold=0.5  # threshold irrelevant here
                )
            y_prob = probs_tensor.cpu().numpy().squeeze()

            # --- Sweep thresholds on the cached probabilities ---------------
            specificities = []
            recalls_fail = []
            for thr in thresholds:
                y_pred = (y_prob >= thr).astype(float)

                # Pass (label 1) is the negative class under the
                # Fail-positive convention, so specificity is recall of
                # class 1.
                spec = recall_score(y_split, y_pred, pos_label=1, zero_division=0)

                # Fail (label 0) is the positive class for recall.
                rec_fail = recall_score(y_split, y_pred, pos_label=0, zero_division=0)

                specificities.append(spec)
                recalls_fail.append(rec_fail)

            fig.add_trace(go.Scatter(
                x=specificities, y=recalls_fail,
                mode="lines",
                name=f"prefix = {k}",
                line=dict(width=2),
            ))

        # --- Layout ---------------------------------------------------------
        # The layout deliberately does NOT specify width/height so the HTML
        # output resizes with the browser window.  To keep the plotting area
        # visually square (essential for an honest reading of the trade-off
        # frontier), we anchor the y-axis's scale to the x-axis via
        # scaleanchor='x'.  Both axes span [0, 1], so one unit on x equals
        # one unit on y in pixels → the chart area remains square regardless
        # of container size.
        title_text = (f"Specificity vs Recall for Fail — {split_name} set"
                      if show_title else "")
        fig.update_layout(
            title=title_text,
            xaxis_title="Specificity (correctly identifying non-at-risk students)",
            yaxis_title="Recall for Fail (correctly identifying at-risk students)",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1),
            legend_title="Prefix Length",
            template="plotly_white",
        )

        _apply_fonts(fig, font_sizes)

        # Add a diagonal reference line.
        fig.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1,
            line=dict(color="grey", width=1, dash="dash"),
        )

        if save_path is not None:
            split_path = save_path.replace(".png", f"_{split_name}.png")
            # Static images use explicit square dimensions so the on-disk
            # PNG/SVG/PDF/EPS match the square aspect of the HTML view.
            save_figure(
                fig, split_path, formats=formats,
                label=f"Spec-vs-recall ({split_name})",
                static_width=750, static_height=750,
            )
        else:
            _place_legend(fig)
            fig.show()


# ---------------------------------------------------------------------------
# Threshold selection
#
# Everything below supports the "select a threshold, then evaluate it"
# workflow.  The selection happens on a chosen "source" dataset (train,
# valid, or train+valid), which determines both the specificity-vs-recall
# curve and the point on it we pick.  The picked threshold is then
# applied to the test set, and the test-set metrics are reported
# alongside the source-set metrics.  The test set is never used to
# decide — only to characterise what the selected threshold actually
# does on truly unseen data.
#
# Three selection rules are supported:
#   - Youden's J:        argmax(recall + specificity - 1)
#   - Cost-weighted:     argmax(w * specificity + (1 - w) * recall)
#   - Target-based:      highest recall subject to specificity >= target,
#                        or highest specificity subject to recall >= target
# ---------------------------------------------------------------------------


def _select_threshold_on_curve(recalls, specificities, thresholds,
                               rule, rule_params):
    """Apply one selection rule to a threshold-parameterised curve.

    The input arrays are aligned: ``recalls[i]``, ``specificities[i]``,
    and ``thresholds[i]`` all describe the same operating point.  This
    function scans those points and returns the index of the one that
    best satisfies the chosen rule.

    Returns a tuple ``(index, info_dict)`` where info_dict contains the
    selected threshold, the recall and specificity there, and a short
    human-readable description of why that point was chosen (useful for
    printing and for inclusion in the CSV output).
    """
    recalls = np.asarray(recalls, dtype=float)
    specs = np.asarray(specificities, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    if rule == "youden":
        # Youden's J is the vertical distance above the chance diagonal
        # on an ROC plot; maximising it is equivalent to finding the
        # threshold where sensitivity+specificity is largest.
        scores = recalls + specs - 1.0
        idx = int(np.argmax(scores))
        desc = f"Youden's J = {scores[idx]:.4f}"

    elif rule == "cost_weighted":
        # A generalisation of Youden that lets the user trade recall
        # against specificity. w=0.5 recovers Youden; w>0.5 favours
        # specificity, i.e. places more emphasis on correctly
        # identifying non-at-risk students.
        w = float(rule_params.get("weight", 0.5))
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"cost_weighted: weight must be in [0, 1], got {w}")
        scores = w * specs + (1.0 - w) * recalls
        idx = int(np.argmax(scores))
        desc = f"cost-weighted score (w={w}) = {scores[idx]:.4f}"

    elif rule == "target_based":
        # A hard operational constraint: pick the best threshold that
        # keeps one metric at or above a specified floor.  Falls back
        # to the closest attainable value when the target is too
        # aggressive for the data to support, with a warning.
        metric = rule_params.get("target_metric", "spec")
        value = float(rule_params["target_value"])

        if metric == "spec":
            mask = specs >= value
            if mask.any():
                candidate_idx = np.where(mask)[0]
                # Among qualifying thresholds, pick the one with the
                # highest recall.  This is the standard reading of
                # "best operating point subject to a specificity floor".
                idx = int(candidate_idx[np.argmax(recalls[candidate_idx])])
                desc = f"spec >= {value}, max recall = {recalls[idx]:.4f}"
            else:
                # Nothing meets the floor; report the closest attainable.
                idx = int(np.argmax(specs))
                desc = (f"WARNING: no threshold reaches spec >= {value}; "
                        f"best attainable spec = {specs[idx]:.4f}")
        elif metric == "recall":
            mask = recalls >= value
            if mask.any():
                candidate_idx = np.where(mask)[0]
                idx = int(candidate_idx[np.argmax(specs[candidate_idx])])
                desc = f"recall >= {value}, max spec = {specs[idx]:.4f}"
            else:
                idx = int(np.argmax(recalls))
                desc = (f"WARNING: no threshold reaches recall >= {value}; "
                        f"best attainable recall = {recalls[idx]:.4f}")
        else:
            raise ValueError(
                f"target_based: target_metric must be 'spec' or 'recall', "
                f"got {metric!r}"
            )

    else:
        raise ValueError(f"Unknown selection rule: {rule!r}")

    return idx, {
        "threshold": float(thresholds[idx]),
        "recall": float(recalls[idx]),
        "specificity": float(specs[idx]),
        "score_description": desc,
    }


def _build_selection_source(splits, source_name):
    """Return (X, y, display_label) for the named data source.

    Accepts 'train', 'valid', 'train_valid', or 'test'.  The first three
    were originally intended for threshold-selection (hence the
    historical name of the function), but 'test' is also accepted now
    because the AUC-by-prefix plot needs to draw a test curve alongside
    the selection-candidate curves.  For 'train_valid' we concatenate
    train and valid; if valid happens to be unavailable the function
    falls back to train alone and warns the caller.
    """
    if source_name == "train":
        X, y = splits["train"]
        return X, y, "training"
    elif source_name == "valid":
        if splits.get("valid") is None:
            raise ValueError(
                "Validation split is not available in this dataset — "
                "cannot use 'valid' as a data source."
            )
        X, y = splits["valid"]
        return X, y, "validation"
    elif source_name == "train_valid":
        if splits.get("valid") is None:
            print("[WARN] 'train_valid' requested but validation is "
                  "unavailable; falling back to training only.")
            X, y = splits["train"]
            return X, y, "training (validation unavailable)"
        X_tr, y_tr = splits["train"]
        X_va, y_va = splits["valid"]
        # Concatenate along the sample axis.  Both arrays have shape
        # (n, timesteps, features) for X and (n,) for y.
        X = np.concatenate([X_tr, X_va], axis=0)
        y = np.concatenate([y_tr, y_va], axis=0)
        return X, y, "train + validation"
    elif source_name == "test":
        X, y = splits["test"]
        return X, y, "test"
    else:
        raise ValueError(f"Unknown data source: {source_name!r}")


def _format_rule_name(rule, rule_params):
    """Produce a short, human-readable name for the rule in titles/filenames."""
    if rule == "youden":
        return "Youden's J"
    elif rule == "cost_weighted":
        w = rule_params.get("weight", 0.5)
        return f"Cost-weighted (w = {w})"
    elif rule == "target_based":
        metric = rule_params.get("target_metric", "spec")
        value = rule_params.get("target_value", "?")
        metric_name = "specificity" if metric == "spec" else "recall"
        return f"Target {metric_name} >= {value}"
    return rule


def plot_threshold_selection(model, splits, selection_sources, rule, rule_params,
                             prefix_lengths_to_plot, save_path=None,
                             n_thresholds=200, formats=SUPPORTED_FORMATS,
                             font_sizes=None, show_title=True):
    """Select a threshold per prefix length on one or more source datasets.

    For each requested selection source (train, valid, or train+valid),
    this function:
      1. Computes specificity-vs-recall curves at each prefix length on
         the source data.
      2. Applies the chosen selection rule to pick a single threshold
         per prefix length.
      3. Evaluates each selected threshold on the *test* data and records
         the resulting metrics.
      4. Prints a table of source- and test-side metrics.
      5. Saves the table as CSV (one file per source).
      6. Produces a specificity-vs-recall plot showing the source curves
         with the selected operating points marked (one plot per source).

    The separation of source (where we decide) and test (where we report)
    is the whole methodological point: any gap between source and test
    metrics at the selected threshold is visible in the table, so you
    can see how much the selection procedure generalised.

    Returns a dict mapping source name to the results DataFrame, for
    programmatic access in addition to the printed/saved output.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[INFO] Plotly is not installed — skipping threshold-selection plot.")
        return {}

    # Thresholds swept on the source.  We start at 0.01 and end at 0.99
    # (rather than 0 and 1) to avoid the degenerate all-zeros-or-all-ones
    # prediction cases at the endpoints, which yield undefined metrics.
    thresholds = np.linspace(0.01, 0.99, n_thresholds)

    # Test data is always the destination of our selected thresholds.
    X_test, y_test = splits["test"]

    rule_name = _format_rule_name(rule, rule_params)
    results_by_source = {}

    for source_name in selection_sources:
        # Build the selection source.
        X_sel, y_sel, source_label = _build_selection_source(splits, source_name)
        print(f"\n--- Threshold selection on '{source_label}' "
              f"({X_sel.shape[0]} samples) using {rule_name} ---")

        curves = {}       # prefix -> (recalls, specs, thresholds)
        results_rows = []

        for k in prefix_lengths_to_plot:
            # Compute predicted probabilities once at this prefix length,
            # separately for the selection source and the test set.
            # threshold=0.5 is passed only because pred_prob_logits
            # requires *some* threshold; we discard its binary output
            # and keep only the probabilities, which are threshold-
            # independent.
            with torch.no_grad():
                _, probs_sel_t, _ = model.pred_prob_logits(
                    X_sel, length=k, threshold=0.5)
                _, probs_test_t, _ = model.pred_prob_logits(
                    X_test, length=k, threshold=0.5)
            y_prob_sel = probs_sel_t.cpu().numpy().squeeze()
            y_prob_test = probs_test_t.cpu().numpy().squeeze()

            # Sweep thresholds on the source. At each threshold, we
            # compute recall for Fail (pos_label=0) and specificity as
            # recall of the negative class Pass (pos_label=1).
            recalls = np.empty(len(thresholds))
            specs = np.empty(len(thresholds))
            for i, thr in enumerate(thresholds):
                y_pred = (y_prob_sel >= thr).astype(float)
                recalls[i] = recall_score(y_sel, y_pred,
                                          pos_label=0, zero_division=0)
                specs[i] = recall_score(y_sel, y_pred,
                                        pos_label=1, zero_division=0)
            curves[k] = (recalls, specs, thresholds.copy())

            # Apply the selection rule to pick one threshold.
            idx, sel_info = _select_threshold_on_curve(
                recalls, specs, thresholds, rule, rule_params)
            chosen_thr = sel_info["threshold"]

            # Evaluate the chosen threshold on the test set.  These are
            # the numbers the paper will report as "performance at the
            # selected operating point".
            y_pred_test = (y_prob_test >= chosen_thr).astype(float)
            test_rec = recall_score(y_test, y_pred_test,
                                    pos_label=0, zero_division=0)
            test_spec = recall_score(y_test, y_pred_test,
                                     pos_label=1, zero_division=0)
            test_prec = precision_score(y_test, y_pred_test,
                                        pos_label=0, zero_division=0)
            test_f1 = f1_score(y_test, y_pred_test,
                               pos_label=0, zero_division=0)
            test_acc = accuracy_score(y_test, y_pred_test)

            results_rows.append({
                "prefix_length": k,
                "selected_threshold": chosen_thr,
                # Source-side metrics (what the selection procedure saw)
                "source_recall": sel_info["recall"],
                "source_specificity": sel_info["specificity"],
                # Test-side metrics (what you'd actually report)
                "test_accuracy": test_acc,
                "test_precision": test_prec,
                "test_recall": test_rec,
                "test_specificity": test_spec,
                "test_f1": test_f1,
                # Diagnostic: how the rule scored the winning threshold
                "selection_score": sel_info["score_description"],
            })

        df = pd.DataFrame(results_rows)
        results_by_source[source_name] = df

        # --- Print a readable summary --------------------------------
        print(df.drop(columns=["selection_score"]).to_string(
            index=False, float_format="%.4f"))

        # --- Save CSV ------------------------------------------------
        if save_path is not None:
            csv_path = save_path.replace(
                ".png", f"_selection_{source_name}_{rule}.csv")
            df.to_csv(csv_path, index=False, float_format="%.6f")
            print(f"[INFO] Selection results saved to {csv_path}")

        # --- Build the plot ------------------------------------------
        fig = go.Figure()

        # Draw the full source curve for each prefix length.  The hover
        # template exposes every swept threshold so you can trace any
        # point on the curve back to its generating threshold.
        for k in prefix_lengths_to_plot:
            recalls, specs, thrs = curves[k]
            customdata = np.stack([thrs, np.full_like(thrs, k)], axis=-1)
            fig.add_trace(go.Scatter(
                x=recalls, y=specs,
                mode="lines",
                name=f"prefix = {k}",
                line=dict(width=2),
                customdata=customdata,
                hovertemplate=(
                    "prefix = %{customdata[1]:.0f}<br>"
                    "threshold = %{customdata[0]:.3f}<br>"
                    "recall = %{x:.3f}<br>"
                    "specificity = %{y:.3f}<extra></extra>"
                ),
                legendgroup=f"prefix_{k}",
            ))

        # Overlay the selected operating points as large star markers.
        # Using one trace with all selected points keeps the legend
        # tidy (one "Selected threshold" entry rather than eight).
        sel_recalls = df["source_recall"].to_numpy()
        sel_specs = df["source_specificity"].to_numpy()
        sel_customdata = np.stack([
            df["prefix_length"].to_numpy(),
            df["selected_threshold"].to_numpy(),
            df["test_recall"].to_numpy(),
            df["test_specificity"].to_numpy(),
        ], axis=-1)
        fig.add_trace(go.Scatter(
            x=sel_recalls, y=sel_specs,
            mode="markers",
            name="Selected threshold",
            marker=dict(symbol="star", size=18,
                        color="black",
                        line=dict(width=1.5, color="white")),
            customdata=sel_customdata,
            hovertemplate=(
                "prefix = %{customdata[0]:.0f}<br>"
                "selected threshold = %{customdata[1]:.3f}<br>"
                "<b>source:</b> recall = %{x:.3f}, spec = %{y:.3f}<br>"
                "<b>test:</b> recall = %{customdata[2]:.3f}, "
                "spec = %{customdata[3]:.3f}<extra></extra>"
            ),
            legendgroup="selected",
        ))

        # Diagonal reference line, same as the characterisation plot.
        fig.add_shape(type="line", x0=0, y0=1, x1=1, y1=0,
                      line=dict(color="grey", width=1, dash="dash"))

        title_text = (f"Threshold selection: {rule_name} on {source_label}"
                      if show_title else "")
        fig.update_layout(
            title=title_text,
            xaxis_title="Recall (Sensitivity)",
            yaxis_title="Specificity",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1),
            legend_title="Prefix Length",
            template="plotly_white",
        )
        _apply_fonts(fig, font_sizes)

        if save_path is not None:
            plot_path = save_path.replace(
                ".png", f"_selection_{source_name}_{rule}.png")
            save_figure(
                fig, plot_path, formats=formats,
                label=f"Threshold selection ({source_name}, {rule})",
                static_width=750, static_height=750,
            )
        else:
            _place_legend(fig)
            fig.show()

    return results_by_source


# ---------------------------------------------------------------------------
# AUC by prefix length
#
# The specificity-vs-recall curves drawn by plot_spec_vs_recall are
# threshold-parameterised — one curve per prefix, the whole curve swept
# by thresholds.  The area under each of those curves is a single
# number that describes the model's ranking ability at that prefix,
# independent of any threshold choice.
#
# This fact gives us a clean tool for *prefix* selection.  If the
# spec-vs-recall area is essentially flat from prefix 8 onwards, then
# choosing prefix 8 rather than prefix 30 costs us almost nothing in
# discriminative capability, but buys us 22 additional weeks of early
# intervention.  The function below computes and plots these areas
# across prefix lengths, optionally flagging the "saturation" point
# where each source's AUC first reaches a chosen fraction of its
# maximum.
# ---------------------------------------------------------------------------


def plot_auc_by_prefix(model, splits, sources, prefix_lengths,
                       saturation_fraction=0.95,
                       compute_saturation_for="all",
                       save_path=None, formats=SUPPORTED_FORMATS,
                       font_sizes=None, show_title=True):
    """Compute and plot ROC-AUC vs prefix length for multiple data sources.

    The area under the specificity-vs-recall curve is mathematically
    identical to the area under the ROC curve (the reflection that
    swaps x=FPR for x=1-FPR=specificity preserves area), so we use
    sklearn's ``roc_auc_score`` as the canonical computation.  The
    resulting number is the probability that a randomly-drawn passing
    student receives a higher predicted probability than a randomly-
    drawn at-risk student — a pure ranking metric that cares about
    the order of predictions, not the threshold used to dichotomise
    them.

    For each requested source (any subset of train, valid, train_valid,
    test) and each prefix length, we compute AUC once and record it.
    The resulting table is printed, saved to CSV, and plotted with one
    line per source.  When ``saturation_fraction`` is positive, we also
    mark the smallest prefix at which each curve first reaches
    ``saturation_fraction * max(AUC on that curve)``; this is a
    heuristic for "where does the model's ranking ability stabilise?"
    that we explain in detail below.

    Parameters
    ----------
    model, splits
        Same shapes as in the other plot functions.
    sources : list[str]
        Any subset of {'train', 'valid', 'train_valid', 'test'}.
    prefix_lengths : list[int]
        Every prefix at which to evaluate AUC.  Because AUC is cheap to
        compute (one pass through sklearn.roc_auc_score per source per
        prefix), the default when called from the CLI is every prefix
        from 1 to max_timesteps, yielding a smooth curve.
    saturation_fraction : float
        The fraction used to define each curve's saturation point.
        Default 0.95.  Set to 0 (or any non-positive value) to suppress
        the saturation markers — useful when you want the raw AUC curves
        without opinionated annotations.
    compute_saturation_for : str
        Which curve(s) should receive saturation-point computation and
        markers.  Allowed values are 'training', 'validation',
        'train_valid', 'test', and 'all'.  This affects only the
        saturation markers/reporting, not which AUC curves are drawn.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[INFO] Plotly is not installed — skipping AUC-by-prefix plot.")
        return None, None

    # Normalise the user-facing saturation-source selector to the
    # internal source names used elsewhere in the script.
    sat_aliases = {
        "training": "train",
        "validation": "valid",
        "train_valid": "train_valid",
        "test": "test",
        "all": "all",
    }
    if compute_saturation_for not in sat_aliases:
        raise ValueError(
            "compute_saturation_for must be one of "
            "{'training', 'validation', 'train_valid', 'test', 'all'}; "
            f"got {compute_saturation_for!r}"
        )
    selected_sat_source = sat_aliases[compute_saturation_for]

    # ---------------------------------------------------------------
    # 1. Compute AUC for every (source, prefix) pair.
    # ---------------------------------------------------------------
    # auc_by_source maps source_name -> (dict of prefix->AUC, display_label)
    # We keep the display label here so the legend in the final plot
    # reads "train + validation" rather than "train_valid".
    auc_by_source = {}

    for source_name in sources:
        X, y, label = _build_selection_source(splits, source_name)
        aucs = {}
        for k in prefix_lengths:
            # pred_prob_logits needs *some* threshold but we only use
            # the probabilities, which are threshold-independent.
            with torch.no_grad():
                _, probs_t, _ = model.pred_prob_logits(
                    X, length=k, threshold=0.5)
            y_prob = probs_t.cpu().numpy().squeeze()

            # roc_auc_score raises ValueError if only one class is
            # present in y (which can happen on very small splits at
            # extreme prefixes).  Recording NaN in that case keeps the
            # curve-drawing logic simple: Plotly just draws a gap there.
            try:
                auc = float(roc_auc_score(y, y_prob))
            except ValueError:
                auc = float("nan")
            aucs[k] = auc

        auc_by_source[source_name] = (aucs, label)

    # ---------------------------------------------------------------
    # 2. Assemble a wide-format DataFrame — one row per prefix, one
    #    column per source.  This is the shape that reads well in a
    #    paper table: "at prefix 10, the model's AUCs on (train,
    #    valid, train+valid, test) were (…, …, …, …)".
    # ---------------------------------------------------------------
    rows = []
    for k in prefix_lengths:
        row = {"prefix_length": k}
        for source_name in sources:
            aucs, _ = auc_by_source[source_name]
            row[f"auc_{source_name}"] = aucs[k]
        rows.append(row)
    df = pd.DataFrame(rows)

    # ---------------------------------------------------------------
    # 3. Compute the saturation prefix for each source.
    #
    # Definition (simple, opinionated, easy to describe in a paper):
    #   saturation_prefix(source) = the smallest prefix k such that
    #     AUC(source, k) >= saturation_fraction * max_k AUC(source, k)
    #
    # This answers the question "how soon does this source's curve
    # reach essentially its peak?".  It is not robust to AUC briefly
    # exceeding the threshold and then falling back below it, but for
    # well-behaved AUC curves (monotone or near-monotone) it gives the
    # answer a human reader would give by eye.
    # ---------------------------------------------------------------
    saturation_info = {}
    if saturation_fraction > 0:
        for source_name in sources:
            if selected_sat_source != "all" and source_name != selected_sat_source:
                saturation_info[source_name] = None
                continue

            aucs, _ = auc_by_source[source_name]
            values = np.array([aucs[k] for k in prefix_lengths],
                              dtype=float)
            valid = ~np.isnan(values)
            if not valid.any():
                saturation_info[source_name] = None
                continue
            peak = float(np.nanmax(values))
            target = saturation_fraction * peak
            reach = valid & (values >= target)
            if reach.any():
                # np.argmax on a boolean array gives the index of the
                # first True value, which is exactly the smallest
                # prefix that meets the criterion.
                first_idx = int(np.argmax(reach))
                saturation_info[source_name] = {
                    "max_auc": peak,
                    "target": target,
                    "prefix": int(prefix_lengths[first_idx]),
                    "auc_at_prefix": float(values[first_idx]),
                }
            else:
                # Shouldn't normally happen since max itself meets the
                # target, but guard anyway.
                saturation_info[source_name] = None

    # ---------------------------------------------------------------
    # 4. Print the summary table and the saturation report.
    # ---------------------------------------------------------------
    print("\n" + "=" * 65)
    print(f"ROC-AUC by prefix length "
          f"(saturation fraction = {saturation_fraction})")
    print("=" * 65)
    print(df.to_string(index=False, float_format="%.4f"))
    print("=" * 65)
    if saturation_fraction > 0:
        print("\nSaturation prefixes:")
        for source_name in sources:
            info = saturation_info.get(source_name)
            _, label = auc_by_source[source_name]
            if info is not None:
                print(f"  {label:>25s}: peak AUC = {info['max_auc']:.4f}; "
                      f"reaches {saturation_fraction:.0%} of peak "
                      f"(= {info['target']:.4f}) at prefix {info['prefix']} "
                      f"where AUC = {info['auc_at_prefix']:.4f}")
            else:
                print(f"  {label:>25s}: saturation undefined "
                      f"(all AUC values are NaN)")

    # ---------------------------------------------------------------
    # 5. Save the CSV (always, when a save_path is supplied).
    # ---------------------------------------------------------------
    if save_path is not None:
        csv_path = save_path.replace(".png", "_auc_by_prefix.csv")
        df.to_csv(csv_path, index=False, float_format="%.6f")
        print(f"[INFO] AUC results saved to {csv_path}")

    # ---------------------------------------------------------------
    # 6. Build the plot.
    # ---------------------------------------------------------------
    fig = go.Figure()

    # A fixed colour scheme keeps train/valid/test visually consistent
    # across runs and across different plots in the paper.
    source_colors = {
        "train":       "#636EFA",   # blue
        "valid":       "#EF553B",   # red
        "train_valid": "#00CC96",   # green
        "test":        "#AB63FA",   # purple
    }
    display_names = {
        "train":       "training",
        "valid":       "validation",
        "train_valid": "train + validation",
        "test":        "test",
    }

    x_vals = np.array(prefix_lengths, dtype=float)
    for source_name in sources:
        aucs, _ = auc_by_source[source_name]
        y_vals = np.array([aucs[k] for k in prefix_lengths], dtype=float)
        color = source_colors.get(source_name)
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines+markers",
            name=display_names.get(source_name, source_name),
            line=dict(width=2, color=color),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{display_names.get(source_name, source_name)}<br>"
                "prefix = %{x:.0f}<br>"
                "AUC = %{y:.4f}<extra></extra>"
            ),
        ))

    # Saturation markers as large stars, one per source that has a
    # defined saturation point.  Grouped in a single trace so the
    # legend shows one entry rather than four.
    if saturation_fraction > 0:
        sat_x, sat_y, sat_customdata = [], [], []
        for source_name in sources:
            info = saturation_info.get(source_name)
            if info is None:
                continue
            sat_x.append(info["prefix"])
            sat_y.append(info["auc_at_prefix"])
            sat_customdata.append([info["max_auc"], info["target"]])
        if sat_x:
            fig.add_trace(go.Scatter(
                x=sat_x, y=sat_y,
                mode="markers",
                name=f"Saturation ({int(saturation_fraction * 100)}% of peak)",
                marker=dict(symbol="star", size=18,
                            color="black",
                            line=dict(width=1.5, color="white")),
                customdata=np.array(sat_customdata, dtype=float),
                hovertemplate=(
                    "Saturation marker<br>"
                    "prefix = %{x:.0f}<br>"
                    "AUC here = %{y:.4f}<br>"
                    "(peak AUC = %{customdata[0]:.4f}, "
                    "threshold = %{customdata[1]:.4f})"
                    "<extra></extra>"
                ),
            ))

    # Reference line at AUC = 0.5 (a random classifier).  Anchoring
    # the plot visually to this floor helps readers judge how far
    # above chance the model actually sits.
    fig.add_shape(
        type="line",
        x0=min(prefix_lengths), y0=0.5,
        x1=max(prefix_lengths), y1=0.5,
        line=dict(color="grey", width=1, dash="dash"),
    )
    fig.add_annotation(
        x=max(prefix_lengths), y=0.5,
        text="chance (AUC = 0.5)",
        showarrow=False,
        yshift=10, xshift=-5,
        xanchor="right",
        font=dict(color="grey"),
    )

    # Layout:
    #   - The y-axis is clipped to [0.5, 1.0].  An AUC below 0.5 means
    #     the model predicts worse than random (strange and worth
    #     investigating if it happens), and showing empty space down
    #     to zero would just compress the region where all the action
    #     actually takes place.
    #   - The x-axis spans the full prefix range with a little padding
    #     so the first and last markers don't sit on the axis line.
    title_text = ("ROC-AUC by Prefix Length" if show_title else "")
    fig.update_layout(
        title=title_text,
        xaxis_title="Prefix Length (Number of Assessments)",
        yaxis_title="ROC-AUC",
        xaxis=dict(range=[min(prefix_lengths) - 0.5,
                          max(prefix_lengths) + 0.5]),
        yaxis=dict(range=[0.5, 1.0]),
        legend_title="Data Source",
        template="plotly_white",
    )
    _apply_fonts(fig, font_sizes)

    if save_path is not None:
        plot_path = save_path.replace(".png", "_auc_by_prefix.png")
        save_figure(
            fig, plot_path, formats=formats,
            label="AUC by prefix",
        )
    else:
        _place_legend(fig)
        fig.show()

    return df, saturation_info


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate accuracy, precision, recall, specificity, F1, and ROC-AUC\n"
            "at given prefix lengths.  Optionally generate an accuracy curve with\n"
            "Gompertz-style curve fitting, or compare a specific metric across\n"
            "multiple decision thresholds.\n\n"
            "Use --dataset to choose which split(s) to evaluate.\n"
            "Accepted forms include a single split (e.g. test), a comma-\n"
            "separated list (e.g. train,valid,test), or all."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model_timestamp",
        type=str,
        required=True,
        help="Timestamp of the saved model directory under models/rnn/.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="test",
        help=(
            "Which dataset split(s) to evaluate on (default: 'test').\n"
            "Accepted values:\n"
            "  train            : training set\n"
            "  valid            : validation set\n"
            "  test             : test set\n"
            "  all              : evaluate all three splits\n"
            "  train,valid,test : comma-separated list of splits to plot\n"
            "Comma-separated lists preserve the order you provide."
        ),
    )
    parser.add_argument(
        "--prefix_lengths",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Space-separated list of prefix lengths to evaluate.\n"
            "If omitted, all available prefix lengths (1 .. max_timesteps)\n"
            "are evaluated."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for binary classification (default: 0.5).",
    )
    parser.add_argument(
        "--years",
        type=str,
        default="2021-2022",
        help="Year string to select the dataset split (default: '2021-2022').",
    )
    parser.add_argument(
        "--feature_group",
        type=str,
        default="all",
        help="Feature group for data loading (default: 'all').",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help=(
            "Path for the output CSV.  Defaults to\n"
            "analysis_output/eval_metrics_<TIMESTAMP>.csv"
        ),
    )
    parser.add_argument(
        "--save_plot",
        action="store_true",
        default=False,
        help="Save a line-chart visualisation of all metrics.",
    )
    parser.add_argument(
        "--plot_accuracy_curve",
        action="store_true",
        default=False,
        help=(
            "Generate an accuracy curve with Gompertz-style curve fitting\n"
            "(1 - a*exp(-b*x)), similar to the plot from 'rnn_torch.py eval'\n"
            "but using the specified --threshold."
        ),
    )
    parser.add_argument(
        "--raw_data_style",
        type=str,
        choices=["scatter", "lines", "both"],
        default="lines",
        help=(
            "How to render raw data in the accuracy curve plot:\n"
            "  scatter : discrete markers only\n"
            "  lines   : connecting lines without markers (default)\n"
            "  both    : markers joined by lines"
        ),
    )
    parser.add_argument(
        "--no_gompertz_fit",
        dest="gompertz_fit",
        action="store_false",
        help="Disable Gompertz curve fitting on the accuracy plot.",
    )
    parser.set_defaults(gompertz_fit=True)
    parser.add_argument(
        "--plot_metric_curve",
        type=str,
        choices=VALID_METRICS,
        default=None,
        metavar="METRIC",
        help=(
            "Plot a single metric across prefix lengths at multiple\n"
            "thresholds (requires --thresholds).  Valid choices:\n"
            "  accuracy, precision, recall, specificity, f1, roc_auc\n"
            "Example: --plot_metric_curve specificity --thresholds 0.5,0.6,0.7"
        ),
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help=(
            "Comma-separated list of thresholds for --plot_metric_curve.\n"
            "Example: --thresholds 0.5,0.55,0.6,0.65,0.7,0.75,0.8"
        ),
    )
    parser.add_argument(
        "--folder_path_models",
        type=str,
        default="models/",
        help="Root folder that contains model checkpoints (default: 'models/').",
    )
    parser.add_argument(
        "--plot_spec_vs_recall",
        action="store_true",
        default=False,
        help=(
            "Plot specificity vs recall by sweeping thresholds.  Shows one\n"
            "curve per prefix length, revealing the trade-off frontier between\n"
            "identifying at-risk students (specificity) and avoiding false\n"
            "alarms (recall).  Use --spec_recall_prefixes to choose which\n"
            "prefix lengths to display (defaults to a sensible subset)."
        ),
    )
    parser.add_argument(
        "--spec_recall_prefixes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Prefix lengths to show in the spec-vs-recall plot.\n"
            "If omitted, a default subset is used (e.g. 3,5,8,10,15,20,30,42).\n"
            "Example: --spec_recall_prefixes 5 8 10 15 20"
        ),
    )
    parser.add_argument(
        "--image_formats",
        type=str,
        nargs="+",
        choices=list(SUPPORTED_FORMATS),
        default=list(SUPPORTED_FORMATS),
        metavar="FMT",
        help=(
            "One or more output formats to produce for each saved plot.\n"
            "Allowed values: html, png, svg, pdf, eps.\n"
            "Default: all five.  Example: --image_formats html png svg\n"
            "\n"
            "Notes:\n"
            "  - HTML is browser-responsive (chart resizes with the window).\n"
            "  - PNG/SVG/PDF require Kaleido (pip install 'plotly[kaleido]').\n"
            "    On Kaleido v1, Chrome must also be installed\n"
            "    (run: plotly_get_chrome).\n"
            "  - EPS is produced by converting the PDF via pdftops\n"
            "    (poppler-utils) or gs (ghostscript).  Install either tool\n"
            "    on your system if you need EPS for journal submission."
        ),
    )

    # ------------------------------------------------------------------
    # Publication-ready font sizes.  Defaults are tuned so that a figure
    # scaled down to a single journal column (~3.5 in at ~200 DPI) remains
    # legible — Plotly's own defaults are too small once the figure is
    # shrunk for print.  Override any of these on a per-journal basis.
    # ------------------------------------------------------------------
    parser.add_argument(
        "--title_font_size",
        type=int,
        default=DEFAULT_FONT_SIZES["title"],
        help=(
            f"Font size (in pixels) for figure titles.\n"
            f"Default: {DEFAULT_FONT_SIZES['title']} (≈ 9 pt printed at 200 DPI)."
        ),
    )
    parser.add_argument(
        "--axis_label_font_size",
        type=int,
        default=DEFAULT_FONT_SIZES["axis_label"],
        help=(
            f"Font size (in pixels) for x- and y-axis titles.\n"
            f"Default: {DEFAULT_FONT_SIZES['axis_label']} (≈ 7 pt printed at 200 DPI)."
        ),
    )
    parser.add_argument(
        "--tick_font_size",
        type=int,
        default=DEFAULT_FONT_SIZES["tick"],
        help=(
            f"Font size (in pixels) for tick labels on both axes.\n"
            f"Default: {DEFAULT_FONT_SIZES['tick']} (≈ 6.5 pt printed at 200 DPI)."
        ),
    )
    parser.add_argument(
        "--legend_font_size",
        type=int,
        default=DEFAULT_FONT_SIZES["legend"],
        help=(
            f"Font size (in pixels) for legend entries and legend title.\n"
            f"Default: {DEFAULT_FONT_SIZES['legend']} (≈ 6.5 pt printed at 200 DPI)."
        ),
    )
    parser.add_argument(
        "--legend_position", "--legend-position",
        dest="legend_position",
        type=str,
        choices=LEGEND_POSITION_CHOICES,
        default=LEGEND_POSITION_DEFAULT,
        help=(
            "Legend placement preset.  Examples: bottom-inbound,\n"
            "bottom-outbound, upper-right-inbound, upper-right-outbound.\n"
            f"Default: {LEGEND_POSITION_DEFAULT}."
        ),
    )
    parser.add_argument(
        "--no_titles",
        action="store_true",
        default=False,
        help=(
            "Suppress in-figure titles on every plot.  Recommended for\n"
            "manuscript figures, where the paper's caption should describe\n"
            "the figure and an in-figure title would be redundant.  When\n"
            "set, Plotly renders no title text and the plot area expands\n"
            "to use the freed-up top margin."
        ),
    )

    # ------------------------------------------------------------------
    # Threshold selection.  These flags activate the "select on source,
    # evaluate on test" workflow.  The flow is:
    #   1. --plot_threshold_selection turns the workflow on.
    #   2. --selection_sources chooses where to build the curve and
    #      apply the rule (one or more of train, valid, train_valid).
    #   3. --selection_rule chooses how to pick a point on the curve.
    #   4. The rule-specific parameters (--selection_weight for
    #      cost_weighted; --selection_target_metric and
    #      --selection_target_value for target_based) fill in the
    #      details when the chosen rule needs them.
    # Any flags that don't apply to the chosen rule are simply ignored.
    # ------------------------------------------------------------------
    parser.add_argument(
        "--plot_threshold_selection",
        action="store_true",
        default=False,
        help=(
            "Select a threshold per prefix length on a chosen source\n"
            "dataset (train, valid, or train+valid), then evaluate the\n"
            "selected threshold on the test set.  Produces one CSV and\n"
            "one specificity-vs-recall plot per source.  See\n"
            "--selection_sources and --selection_rule to configure."
        ),
    )
    parser.add_argument(
        "--selection_sources",
        type=str,
        nargs="+",
        choices=["train", "valid", "train_valid"],
        default=["train_valid"],
        metavar="SRC",
        help=(
            "One or more data sources on which to perform threshold\n"
            "selection.  Allowed values:\n"
            "  train       : training set only (biased by memorisation)\n"
            "  valid       : validation set only (honest but noisy)\n"
            "  train_valid : train + validation combined (less noisy but\n"
            "                still partially biased by training)\n"
            "Default: train_valid.  Example: --selection_sources train valid train_valid"
        ),
    )
    parser.add_argument(
        "--selection_rule",
        type=str,
        choices=["youden", "cost_weighted", "target_based"],
        default="cost_weighted",
        help=(
            "The rule used to pick one threshold from the swept curve.\n"
            "  youden        : maximise recall + specificity - 1.\n"
            "  cost_weighted : maximise w*spec + (1-w)*recall; see\n"
            "                  --selection_weight.\n"
            "  target_based  : best threshold subject to a hard\n"
            "                  constraint on one metric; see\n"
            "                  --selection_target_metric and\n"
            "                  --selection_target_value.\n"
            "Default: cost_weighted (with default weight 0.5 = Youden)."
        ),
    )
    parser.add_argument(
        "--selection_weight",
        type=float,
        default=0.5,
        help=(
            "Weight w for --selection_rule cost_weighted.  The objective\n"
            "is w*specificity + (1-w)*recall.\n"
            "  w = 0.5  : equal weight (equivalent to Youden's J)\n"
            "  w > 0.5  : favour specificity (fewer missed at-risk)\n"
            "  w < 0.5  : favour recall (fewer false alarms)\n"
            "Default: 0.5."
        ),
    )
    parser.add_argument(
        "--selection_target_metric",
        type=str,
        choices=["spec", "recall"],
        default="spec",
        help=(
            "Which metric carries the hard constraint for --selection_rule\n"
            "target_based.  'spec' means 'specificity >= target_value'\n"
            "(then maximise recall); 'recall' means 'recall >= target_value'\n"
            "(then maximise specificity).  Default: spec."
        ),
    )
    parser.add_argument(
        "--selection_target_value",
        type=float,
        default=0.85,
        help=(
            "Numeric floor for --selection_rule target_based.  If\n"
            "--selection_target_metric is 'spec', this is the minimum\n"
            "acceptable specificity; if 'recall', the minimum recall.\n"
            "Default: 0.85."
        ),
    )
    parser.add_argument(
        "--selection_prefixes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Prefix lengths at which to perform threshold selection.\n"
            "If omitted, a sensible default subset is used (3, 5, 8, 10,\n"
            "15, 20, 30, and the maximum prefix).  Example:\n"
            "--selection_prefixes 5 10 20"
        ),
    )

    # ------------------------------------------------------------------
    # AUC by prefix length.  A diagnostic for *prefix* selection — the
    # decision about how many assessments the model needs to see — as
    # opposed to threshold selection, which is about what to do with the
    # model's output at a fixed prefix.  These two decisions are
    # cleanly separable because AUC is threshold-agnostic.
    # ------------------------------------------------------------------
    parser.add_argument(
        "--plot_auc_by_prefix",
        action="store_true",
        default=False,
        help=(
            "Compute ROC-AUC at every prefix length and plot it as a\n"
            "line (one line per data source).  AUC is threshold-\n"
            "independent, so this answers 'how does the model's\n"
            "ranking ability evolve as more assessments accumulate?'\n"
            "without being confounded by any threshold-selection\n"
            "procedure.  See --auc_sources, --auc_prefixes, and\n"
            "--auc_saturation_fraction to configure."
        ),
    )
    parser.add_argument(
        "--auc_sources",
        type=str,
        nargs="+",
        choices=["train", "valid", "train_valid", "test"],
        default=None,
        metavar="SRC",
        help=(
            "One or more data sources on which to compute AUC.  Allowed\n"
            "values: train, valid, train_valid, test.\n"
            "If omitted, the script follows --dataset: for example,\n"
            "--dataset train,valid,test produces exactly those three\n"
            "curves.  Use --auc_sources explicitly only when you want a\n"
            "different set, such as including train_valid."
        ),
    )
    parser.add_argument(
        "--auc_prefixes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Prefix lengths at which to evaluate AUC.  If omitted, every\n"
            "prefix from 1 to max_timesteps is used (AUC is cheap to\n"
            "compute so the default is dense, giving a smooth curve).\n"
            "Example: --auc_prefixes 1 2 3 5 10 15 20 30 42"
        ),
    )
    parser.add_argument(
        "--auc_saturation_fraction",
        type=float,
        default=0.95,
        help=(
            "Fraction of each curve's peak AUC that defines the curve's\n"
            "saturation prefix (the smallest prefix at which AUC first\n"
            "reaches this fraction of its peak).  Default 0.95.  Set to\n"
            "0 to suppress saturation markers entirely — useful if you\n"
            "want the raw AUC curves without opinionated annotations."
        ),
    )

    parser.add_argument(
        "--compute-saturation-for", "--compute_saturation_for",
        dest="compute_saturation_for",
        type=str,
        choices=["training", "validation", "train_valid", "test", "all"],
        default="all",
        help=(
            "Choose which AUC curve(s) should have saturation points\n"
            "computed and annotated.  Allowed values: training,\n"
            "validation, train_valid, test, all.  Default: all.\n"
            "Example: --compute-saturation-for training"
        ),
    )

    args = parser.parse_args()

    global CURRENT_LEGEND_POSITION
    CURRENT_LEGEND_POSITION = args.legend_position

    # Bundle the four font-size CLI flags into a single dict for easy
    # passing to every plot function.  Any plot function that receives
    # this will delegate to _apply_fonts, which unifies typography across
    # all figures the script produces.
    font_sizes = {
        "title": args.title_font_size,
        "axis_label": args.axis_label_font_size,
        "tick": args.tick_font_size,
        "legend": args.legend_font_size,
    }

    # --- Validate --plot_metric_curve / --thresholds pairing ----------------
    if args.plot_metric_curve and args.thresholds is None:
        parser.error("--plot_metric_curve requires --thresholds.")
    if args.thresholds and args.plot_metric_curve is None:
        parser.error("--thresholds requires --plot_metric_curve.")

    # Parse comma-separated thresholds
    thresholds_list = None
    if args.thresholds is not None:
        try:
            thresholds_list = [float(t.strip()) for t in args.thresholds.split(",")]
        except ValueError:
            parser.error(f"Invalid --thresholds format: '{args.thresholds}'. "
                         f"Use comma-separated numbers, e.g. 0.5,0.6,0.7")

    # --- 1. Load the model --------------------------------------------------
    print(f"Loading model from timestamp: {args.model_timestamp}")
    model = load_single_model(
        args.model_timestamp, folder_path=args.folder_path_models
    )

    # --- 2. Load the dataset splits -----------------------------------------
    print(f"Loading data (years={args.years}, feature_group={args.feature_group})")
    splits, header = load_data(
        years=args.years, feature_group=args.feature_group
    )

    # Determine which splits to evaluate.  --dataset accepts either a
    # single split name (e.g. "test"), the special value "all", or a
    # comma-separated list such as "train,valid,test".
    dataset_tokens = [tok.strip() for tok in args.dataset.split(",") if tok.strip()]
    if not dataset_tokens:
        parser.error("--dataset cannot be empty. Use a split name such as 'test' or a comma-separated list such as 'train,valid,test'.")

    valid_dataset_tokens = {"train", "valid", "test", "all"}
    invalid_dataset_tokens = [tok for tok in dataset_tokens if tok not in valid_dataset_tokens]
    if invalid_dataset_tokens:
        parser.error(
            "Invalid value(s) for --dataset: {}. Allowed values are train, valid, test, all, or a comma-separated combination of train/valid/test.".format(
                ", ".join(invalid_dataset_tokens)
            )
        )

    if "all" in dataset_tokens:
        if len(dataset_tokens) > 1:
            parser.error("When 'all' is used in --dataset, it must be the only value.")
        splits_to_eval = ["train", "valid", "test"]
    else:
        # Deduplicate while preserving the user-specified order.
        splits_to_eval = list(dict.fromkeys(dataset_tokens))

    # Validate that the requested splits are available
    for name in splits_to_eval:
        if splits[name] is None:
            print(f"[ERROR] The '{name}' split is not available in this dataset.")
            sys.exit(1)

    # Print split sizes and determine max timesteps
    first_X, _ = splits[splits_to_eval[0]]
    max_timesteps = first_X.shape[1]
    for name in splits_to_eval:
        X_tmp, _ = splits[name]
        print(f"  {name:>5s} set size : {X_tmp.shape[0]} samples")
    print(f"  Max timesteps : {max_timesteps}")

    # --- 3. Determine which prefix lengths to evaluate ----------------------
    if args.prefix_lengths is not None:
        prefix_lengths = sorted(args.prefix_lengths)
        invalid = [k for k in prefix_lengths if k < 1 or k > max_timesteps]
        if invalid:
            print(
                f"[ERROR] Prefix lengths {invalid} are out of range "
                f"[1, {max_timesteps}]. Aborting."
            )
            sys.exit(1)
    else:
        prefix_lengths = list(range(1, max_timesteps + 1))

    print(f"Evaluating at {len(prefix_lengths)} prefix length(s): "
          f"{prefix_lengths if len(prefix_lengths) <= 10 else f'{prefix_lengths[:5]} ... {prefix_lengths[-3:]}'}")

    # --- 4. Evaluate each split (single threshold) --------------------------
    all_results = {}
    accuracy_data = {}

    for name in splits_to_eval:
        X_split, y_split = splits[name]
        print(f"\n--- Evaluating on {name} set (threshold={args.threshold:.2f}) ---")

        df = evaluate_at_prefix_lengths(
            model, X_split, y_split, prefix_lengths,
            threshold=args.threshold,
        )
        df.insert(0, "dataset", name)
        all_results[name] = df
        accuracy_data[name] = df["accuracy"].tolist()

    combined_df = pd.concat(all_results.values(), ignore_index=True)

    # --- 5. Print the results table -----------------------------------------
    print("\n" + "=" * 85)
    print("Evaluation Results (threshold = {:.2f})".format(args.threshold))
    print("=" * 85)
    print(combined_df.to_string(index=False, float_format="%.4f"))
    print("=" * 85)

    # --- 6. Save to CSV -----------------------------------------------------
    if args.output_csv is None:
        ts = args.model_timestamp.lstrip("_")
        output_dir = "analysis_output"
        os.makedirs(output_dir, exist_ok=True)
        output_csv = os.path.join(output_dir, f"eval_metrics_{ts}.csv")
    else:
        output_csv = args.output_csv
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    combined_df.to_csv(output_csv, index=False, float_format="%.6f")
    print(f"\n[INFO] Results saved to {output_csv}")

    # --- 7. Optionally plot all metrics -------------------------------------
    if args.save_plot:
        for name, df in all_results.items():
            df_plot = df.drop(columns=["dataset"])
            suffix = f" — {name}" if len(splits_to_eval) > 1 else ""
            plot_path = output_csv.replace(".csv", f"_{name}.png")
            plot_metrics(df_plot, title_suffix=suffix, save_path=plot_path,
                         formats=args.image_formats, font_sizes=font_sizes,
                         show_title=not args.no_titles)

    # --- 8. Optionally generate the accuracy curve --------------------------
    if args.plot_accuracy_curve:
        acc_curve_path = output_csv.replace(".csv", "_accuracy_curve.png")
        plot_accuracy_curve(
            accuracy_data, prefix_lengths,
            threshold=args.threshold,
            raw_data_style=args.raw_data_style,
            gompertz_fit=args.gompertz_fit,
            save_path=acc_curve_path,
            formats=args.image_formats,
            font_sizes=font_sizes,
            show_title=not args.no_titles,
        )

    # --- 9. Optionally plot a single metric across thresholds ---------------
    if args.plot_metric_curve and thresholds_list:
        metric_name = args.plot_metric_curve
        display_name = METRIC_DISPLAY_NAMES.get(metric_name, metric_name)

        print(f"\n--- Evaluating {display_name} across thresholds: "
              f"{thresholds_list} ---")

        for split_name in splits_to_eval:
            X_split, y_split = splits[split_name]
            metric_by_threshold = {}

            for thr in thresholds_list:
                df_thr = evaluate_at_prefix_lengths(
                    model, X_split, y_split, prefix_lengths,
                    threshold=thr,
                )
                metric_by_threshold[thr] = df_thr[metric_name].tolist()

            curve_path = output_csv.replace(
                ".csv", f"_{metric_name}_{split_name}.png"
            )
            plot_metric_curve(
                metric_name=metric_name,
                split_name=split_name,
                prefix_lengths=prefix_lengths,
                thresholds=thresholds_list,
                metric_values_by_threshold=metric_by_threshold,
                save_path=curve_path,
                formats=args.image_formats,
                font_sizes=font_sizes,
                show_title=not args.no_titles,
            )

    # --- 10. Optionally plot specificity vs recall frontier -----------------
    if args.plot_spec_vs_recall:
        # Determine which prefix lengths to show as curves
        if args.spec_recall_prefixes is not None:
            sr_prefixes = sorted(args.spec_recall_prefixes)
        else:
            # Sensible default: a handful of prefix lengths that span the
            # range, focusing on the early region where intervention matters
            candidates = [3, 5, 8, 10, 15, 20, 30, max_timesteps]
            sr_prefixes = sorted(set(
                k for k in candidates if 1 <= k <= max_timesteps
            ))

        print(f"\n--- Plotting specificity vs recall for prefixes: "
              f"{sr_prefixes} ---")

        sr_path = output_csv.replace(".csv", "_spec_vs_recall.png")
        plot_spec_vs_recall(
            model=model,
            splits=splits,
            splits_to_eval=splits_to_eval,
            prefix_lengths_to_plot=sr_prefixes,
            save_path=sr_path,
            formats=args.image_formats,
            font_sizes=font_sizes,
            show_title=not args.no_titles,
        )

    # --- 11. Optionally perform threshold selection --------------------------
    if args.plot_threshold_selection:
        # Decide which prefix lengths to run selection over.  Fall back to
        # the same default as the spec-vs-recall plot when the user has
        # not specified anything.
        if args.selection_prefixes is not None:
            sel_prefixes = sorted(args.selection_prefixes)
            invalid = [k for k in sel_prefixes if k < 1 or k > max_timesteps]
            if invalid:
                print(f"[ERROR] --selection_prefixes {invalid} out of range "
                      f"[1, {max_timesteps}]. Aborting.")
                sys.exit(1)
        else:
            candidates = [3, 5, 8, 10, 15, 20, 30, max_timesteps]
            sel_prefixes = sorted(set(
                k for k in candidates if 1 <= k <= max_timesteps
            ))

        # Pack the rule-specific parameters into a dict.  We always pass
        # all of them; _select_threshold_on_curve will read only the
        # ones relevant to the chosen rule.
        rule_params = {
            "weight": args.selection_weight,
            "target_metric": args.selection_target_metric,
            "target_value": args.selection_target_value,
        }

        print(f"\n--- Threshold selection workflow ---")
        print(f"  Sources: {args.selection_sources}")
        print(f"  Rule:    {args.selection_rule}")
        if args.selection_rule == "cost_weighted":
            print(f"    weight (favouring specificity when > 0.5): "
                  f"{args.selection_weight}")
        elif args.selection_rule == "target_based":
            print(f"    target {args.selection_target_metric} >= "
                  f"{args.selection_target_value}")
        print(f"  Prefix lengths: {sel_prefixes}")

        sel_path = output_csv.replace(".csv", ".png")
        plot_threshold_selection(
            model=model,
            splits=splits,
            selection_sources=args.selection_sources,
            rule=args.selection_rule,
            rule_params=rule_params,
            prefix_lengths_to_plot=sel_prefixes,
            save_path=sel_path,
            formats=args.image_formats,
            font_sizes=font_sizes,
            show_title=not args.no_titles,
        )

    # --- 12. Optionally compute AUC by prefix length ------------------------
    if args.plot_auc_by_prefix:
        # Default to every prefix from 1 to max_timesteps.  AUC is cheap
        # to compute (one sklearn call per source per prefix), so a dense
        # sweep is the natural choice — it produces a smooth curve that
        # makes plateau and saturation visible at a glance.
        if args.auc_prefixes is not None:
            auc_prefixes = sorted(args.auc_prefixes)
            invalid = [k for k in auc_prefixes
                       if k < 1 or k > max_timesteps]
            if invalid:
                print(f"[ERROR] --auc_prefixes {invalid} out of range "
                      f"[1, {max_timesteps}]. Aborting.")
                sys.exit(1)
        else:
            auc_prefixes = list(range(1, max_timesteps + 1))

        # If the user did not explicitly specify --auc_sources, follow
        # the dataset selection exactly.  In particular,
        # --dataset train,valid,test should produce exactly those three
        # curves and should not silently add train_valid.
        if args.auc_sources is None:
            auc_sources = list(splits_to_eval)
        else:
            # Respect the user's explicit AUC source request.
            auc_sources = list(args.auc_sources)

        print(f"\n--- AUC-by-prefix workflow ---")
        print(f"  Sources:              {auc_sources}")
        print(f"  Prefix range:         {auc_prefixes[0]}..{auc_prefixes[-1]} "
              f"({len(auc_prefixes)} values)")
        print(f"  Saturation fraction:  {args.auc_saturation_fraction}")
        print(f"  Compute saturation for: {args.compute_saturation_for}")

        auc_path = output_csv.replace(".csv", ".png")
        plot_auc_by_prefix(
            model=model,
            splits=splits,
            sources=auc_sources,
            prefix_lengths=auc_prefixes,
            saturation_fraction=args.auc_saturation_fraction,
            compute_saturation_for=args.compute_saturation_for,
            save_path=auc_path,
            formats=args.image_formats,
            font_sizes=font_sizes,
            show_title=not args.no_titles,
        )

    return combined_df


if __name__ == "__main__":
    main()
    print("Finished.")
