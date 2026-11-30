"""Shared leaderboard HTML-building utilities for AutoML training components.

Used by AutoGluon training components to render their model leaderboards.
"""

import html as _html_module
import math
from pathlib import Path


def _format_metric_value(value):
    """Render a leaderboard metric as a fixed 4-decimal string.

    ``round(4)`` alone drops trailing zeros when the value is later stringified
    (e.g. ``-4`` renders as ``"-4.0"``), so format to a string here instead
    (e.g. ``-4`` -> ``"-4.0000"``, ``-18.33214157590419`` -> ``"-18.3321"``).
    Non-finite values (``NaN``/``inf``) and non-numeric values pass through unchanged.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return value
    return f"{value:.4f}"


def _build_leaderboard_table(df, *, highlight_winner: bool = False) -> str:
    """Build table HTML with Notebook and Predictor as separate URI columns.

    Args:
        df: DataFrame with columns including ``notebook``, ``predictor``, and metric columns.
            Must have an ``index.name`` attribute and support ``iterrows()``.
        highlight_winner: Emphasize the row whose rank is 1.

    Returns:
        HTML string for the leaderboard ``<table>``.
    """
    display_cols = [c for c in df.columns if c not in ("notebook", "predictor")]
    rows = []
    rows.append(
        "<thead><tr>"
        + "".join(f"<th>{_html_module.escape(str(c))}</th>" for c in [df.index.name or "rank"] + display_cols)
        + "<th>Notebook</th><th>Predictor</th></tr></thead><tbody>"
    )
    for idx, row in df.iterrows():
        cells = [f"<td>{_html_module.escape(str(idx))}</td>"]
        for col in display_cols:
            val = row[col]
            cells.append(f"<td>{_html_module.escape(str(val))}</td>")
        for name in ("notebook", "predictor"):
            uri = row[name]
            if not isinstance(uri, str) or not uri:
                cells.append("<td></td>")
                continue
            uri = _html_module.escape(uri)
            cells.append(
                '<td class="uri-cell">'
                f'<a href="{uri}" class="uri-link" data-uri="{uri}" target="_blank" rel="noopener">URI</a>'
                '<div class="uri-popover" role="dialog" aria-label="URI" hidden>'
                '<pre class="uri-popover-text"></pre>'
                '<button type="button" class="uri-popover-close" aria-label="Close">×</button>'
                "</div></td>"
            )
        row_start = '<tr class="rank-1">' if highlight_winner and idx == 1 else "<tr>"
        rows.append(row_start + "".join(cells) + "</tr>")
    return "<table>" + "".join(rows) + "</tbody></table>"


def _build_leaderboard_html(
    template_path: str | Path,
    table_html: str,
    eval_metric: str,
    best_model_name: str,
    num_models: int,
    *,
    heading: str = "AutoML Model Leaderboard",
    description: str = "",
) -> str:
    """Build leaderboard HTML by substituting placeholders in the shared template.

    Args:
        template_path: Path to ``leaderboard_html_template.html``.
        table_html: HTML string produced by ``_build_leaderboard_table``.
        eval_metric: Metric name displayed in the header.
        best_model_name: Display name of the top-ranked model.
        num_models: Total number of models in the leaderboard.
        heading: Report heading.
        description: Optional plain-text explanation below the ranking summary.

    Returns:
        Complete HTML string for the leaderboard page.
    """
    with Path(template_path).open("r", encoding="utf-8") as f:
        template = f.read()
    note = f'<p class="description">{_html_module.escape(description)}</p>' if description else ""
    return (
        template.replace("__TABLE_HTML__", table_html)
        .replace("__NUM_MODELS__", str(num_models))
        .replace("__EVAL_METRIC__", _html_module.escape(eval_metric))
        .replace("__BEST_MODEL_NAME__", _html_module.escape(best_model_name))
        .replace("__HEADING__", _html_module.escape(heading))
        .replace("__DESCRIPTION__", note)
    )
