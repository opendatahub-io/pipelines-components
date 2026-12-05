"""Shared leaderboard HTML-building utilities for AutoML training components.

Used by AutoGluon training components to render their model leaderboards.
"""

import html as _html_module
import math
from base64 import b64encode
from io import BytesIO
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


def _build_leaderboard_table(df, *, highlight_winner: bool = False, include_details: bool = False) -> str:
    """Build table HTML with Notebook and Predictor as separate URI columns.

    Args:
        df: DataFrame with columns including ``notebook``, ``predictor``, and metric columns.
            Must have an ``index.name`` attribute and support ``iterrows()``.
        highlight_winner: Emphasize the row whose rank is 1.
        include_details: Render the ``details`` column as expandable label-value pairs.

    Returns:
        HTML string for the leaderboard ``<table>``.
    """
    special_columns = ("details", "notebook", "predictor") if include_details else ("notebook", "predictor")
    display_cols = [c for c in df.columns if c not in special_columns]
    rows = []
    rows.append(
        "<thead><tr>"
        + "".join(f"<th>{_html_module.escape(str(c))}</th>" for c in [df.index.name or "rank"] + display_cols)
        + ("<th>Details</th>" if include_details else "")
        + "<th>Notebook</th><th>Predictor</th></tr></thead><tbody>"
    )
    for idx, row in df.iterrows():
        cells = [f"<td>{_html_module.escape(str(idx))}</td>"]
        for col in display_cols:
            val = row[col]
            cells.append(f"<td>{_html_module.escape(str(val))}</td>")
        if include_details:
            details = "".join(
                f"<dt>{_html_module.escape(label)}</dt><dd>{_html_module.escape(str(value))}</dd>"
                for label, value in row["details"].items()
            )
            cells.append(
                f"<td><details><summary>View</summary><dl>{details}</dl></details></td>" if details else "<td></td>"
            )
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


def _render_training_progress_chart(series, *, metric: str, by_step: bool, upper: float) -> str:
    """Plot tuning history using a shared score range across both views."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(9, 3.75), layout="constrained")
    axis = figure.subplots()
    styles = (("#255bb5", "o", "-"), ("#9a4722", "s", "--"), ("#286f62", "^", "-."))
    max_elapsed = max(points[-1]["elapsed_seconds"] for points in series.values())
    time_divisor, time_unit = (60, "minutes") if max_elapsed >= 120 else (1, "seconds")
    final_scores = []
    for index, (name, points) in enumerate(series.items()):
        color, marker, line_style = styles[index % len(styles)]
        if by_step:
            # Multiple validation checks can share an optimizer step. Show the latest check at that step.
            scores_by_step = {point["step"]: point["value"] for point in points}
            positions, scores = zip(*sorted(scores_by_step.items()), strict=True)
        else:
            positions = [point["elapsed_seconds"] / time_divisor for point in points]
            scores = [point["value"] for point in points]
        axis.plot(
            positions,
            scores,
            label=name,
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=2.25,
            markersize=4.5,
            clip_on=False,
        )
        final_scores.append(f"{name}: {scores[-1]:.4g}")
    x_label = "Training step" if by_step else f"Elapsed fit time ({time_unit})"
    axis.set_xlabel(x_label, fontsize=12, labelpad=8)
    axis.set_ylabel(f"Tuning {metric}", fontsize=12, labelpad=8)
    axis.set_xlim(0, max(1 if by_step else 0.01, axis.get_xlim()[1]))
    axis.set_ylim(0, upper)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=by_step, min_n_ticks=2))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color("#a7b3c1")
    axis.tick_params(colors="#465561", labelsize=11)
    axis.set_axisbelow(True)
    axis.grid(color="#e3e9f0")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=min(3, len(series)), frameon=False)

    chart = BytesIO()
    figure.savefig(chart, format="png", dpi=140)
    encoded = b64encode(chart.getvalue()).decode("ascii")
    alt = _html_module.escape(f"Tuning {metric} by {x_label.lower()}. Final scores: {', '.join(final_scores)}.")
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}">'


def _build_training_progress(series, *, metric: str, lower_is_better: bool) -> str:
    """Render a self-contained chart with step and elapsed-time views."""
    opening = '<details class="training-progress" open><summary>Training progress</summary>'
    if not series:
        return opening + "<p>No tuning measurements were recorded.</p></details>"

    highest_score = max(point["value"] for points in series.values() for point in points)
    upper = (highest_score * 1.08 or 1) if lower_is_better else 1
    step_chart = _render_training_progress_chart(series, metric=metric, by_step=True, upper=upper)
    time_chart = _render_training_progress_chart(series, metric=metric, by_step=False, upper=upper)
    direction = "Lower is better" if lower_is_better else "Higher is better"
    return (
        opening
        + f"<p>Each marker is a validation check on the tuning split. {direction}.</p>"
        + '<fieldset class="training-progress-views"><legend>Compare by</legend>'
        + '<input id="training-progress-step" type="radio" name="training-progress-view" checked>'
        + '<label for="training-progress-step">Training step</label>'
        + '<input id="training-progress-time" type="radio" name="training-progress-view">'
        + '<label for="training-progress-time">Elapsed fit time</label>'
        + f'<figure class="training-progress-step">{step_chart}'
        + "<figcaption>Shows the last validation check at each optimizer step.</figcaption></figure>"
        + f'<figure class="training-progress-time">{time_chart}'
        + "<figcaption>Time starts at each model's fit call and includes setup.</figcaption></figure>"
        + "</fieldset></details>"
    )


def _build_leaderboard_html(
    template_path: str | Path,
    table_html: str,
    eval_metric: str,
    best_model_name: str,
    num_models: int,
    *,
    heading: str = "AutoML Model Leaderboard",
    description: str = "",
    winner_label: str = "Best model",
    winner_note: str = "",
    training_progress_html: str = "",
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
        winner_label: Label for the top-ranked model.
        winner_note: Optional plain-text status for the top-ranked model.
        training_progress_html: Optional chart built by ``_build_training_progress``.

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
        .replace("__WINNER_LABEL__", _html_module.escape(winner_label))
        .replace("__WINNER_NOTE__", f" · {_html_module.escape(winner_note)}" if winner_note else "")
        .replace("__HEADING__", _html_module.escape(heading))
        .replace("__DESCRIPTION__", note)
        .replace("__LAYOUT_CLASS__", " has-training-progress" if training_progress_html else "")
        .replace("__TRAINING_PROGRESS_HTML__", training_progress_html)
    )
