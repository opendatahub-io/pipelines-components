"""Tests for shared leaderboard utility functions in leaderboard_utils.py."""

import math
from pathlib import Path
from unittest import mock

import pytest

# Importable via the sys.path insertion in components/training/automl/conftest.py,
# which replicates what KFP does at container runtime (adding the embedded
# artifact directory to sys.path).
from .. import leaderboard_utils
from ..leaderboard_utils import _build_leaderboard_html, _build_leaderboard_table, _format_metric_value


@pytest.fixture()
def template_path():
    """Path to the shared leaderboard HTML template."""
    return Path(__file__).resolve().parent.parent / "leaderboard_html_template.html"


class TestFormatMetricValue:
    """Tests for _format_metric_value."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (-4, "-4.0000"),
            (-16, "-16.0000"),
            (3.930903911590576, "3.9309"),
            (-2.447969763208402, "-2.4480"),
            (-0.25757575757575757, "-0.2576"),
            (-0.22098441196210455, "-0.2210"),
            (-18.33214157590419, "-18.3321"),
            (-5.992558824413116, "-5.9926"),
            (-2.44797034794401, "-2.4480"),
            (-0.09377590974198631, "-0.0938"),
            (0, "0.0000"),
        ],
    )
    def test_formats_to_fixed_four_decimals(self, value, expected):
        """Values render with exactly 4 decimals, including trailing zeros for whole numbers."""
        assert _format_metric_value(value) == expected

    def test_nan_passes_through_unchanged(self):
        """NaN is not stringified so it still serializes as JSON null downstream."""
        value = float("nan")
        result = _format_metric_value(value)
        assert isinstance(result, float)
        assert math.isnan(result)

    def test_infinite_values_pass_through_unchanged(self):
        """Infinite values are not stringified."""
        assert _format_metric_value(float("inf")) == float("inf")
        assert _format_metric_value(float("-inf")) == float("-inf")

    def test_bool_passes_through_unchanged(self):
        """Bool is an int subclass; it must not be formatted as a decimal string."""
        assert _format_metric_value(True) is True
        assert _format_metric_value(False) is False

    def test_non_numeric_passes_through_unchanged(self):
        """Non-numeric values (strings, None) are returned unchanged."""
        assert _format_metric_value("n/a") == "n/a"
        assert _format_metric_value(None) is None


class TestBuildLeaderboardTable:
    """Tests for _build_leaderboard_table."""

    def _make_df(self, rows, columns, index_name="rank"):
        """Build a mock DataFrame usable by _build_leaderboard_table."""
        df = mock.MagicMock()
        df.columns = columns
        df.index.name = index_name
        df.iterrows.return_value = list(rows)
        return df

    def test_basic_html_structure(self):
        """Output is a valid table with thead and tbody."""
        columns = ["model", "rmse", "notebook", "predictor"]
        rows = [(1, {"model": "M1", "rmse": 0.5, "notebook": "http://nb", "predictor": "http://pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert html.startswith("<table>")
        assert html.endswith("</table>")
        assert "<thead>" in html
        assert "<tbody>" in html

    def test_header_contains_rank_and_metric_columns(self):
        """Header row has rank, metric columns, Notebook, Predictor."""
        columns = ["model", "rmse", "notebook", "predictor"]
        rows = [(1, {"model": "M1", "rmse": 0.5, "notebook": "nb", "predictor": "pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert "<th>rank</th>" in html
        assert "<th>model</th>" in html
        assert "<th>rmse</th>" in html
        assert "<th>Notebook</th>" in html
        assert "<th>Predictor</th>" in html

    def test_notebook_and_predictor_not_regular_columns(self):
        """'notebook' and 'predictor' do not appear as plain <th> column headers."""
        columns = ["model", "notebook", "predictor"]
        rows = [(1, {"model": "M1", "notebook": "nb", "predictor": "pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert "<th>notebook</th>" not in html
        assert "<th>predictor</th>" not in html

    def test_uri_cells_have_popover_structure(self):
        """Notebook and predictor cells use uri-cell/uri-link/uri-popover markup."""
        columns = ["model", "notebook", "predictor"]
        rows = [(1, {"model": "M1", "notebook": "http://example.com/nb", "predictor": "http://example.com/pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert 'class="uri-cell"' in html
        assert 'class="uri-link"' in html
        assert 'class="uri-popover"' in html
        assert 'data-uri="http://example.com/nb"' in html
        assert 'data-uri="http://example.com/pred"' in html

    def test_html_special_characters_escaped(self):
        """Values containing HTML special characters are escaped."""
        columns = ["model", "notebook", "predictor"]
        rows = [(1, {"model": 'Model<1>&"', "notebook": "http://nb", "predictor": "http://pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert "Model&lt;1&gt;&amp;&quot;" in html
        assert "Model<1>&" not in html

    def test_multiple_rows_all_present(self):
        """All rows appear in the output and row count matches."""
        columns = ["model", "rmse", "notebook", "predictor"]
        rows = [
            (1, {"model": "ModelA", "rmse": 0.3, "notebook": "nb1", "predictor": "pred1"}),
            (2, {"model": "ModelB", "rmse": 0.5, "notebook": "nb2", "predictor": "pred2"}),
            (3, {"model": "ModelC", "rmse": 0.8, "notebook": "nb3", "predictor": "pred3"}),
        ]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert "ModelA" in html
        assert "ModelB" in html
        assert "ModelC" in html
        # 3 data rows + 1 header row in <thead>
        assert html.count("<tr>") == 4

    def test_row_index_included_as_first_cell(self):
        """The row index (rank) is rendered as the first <td> in each row."""
        columns = ["model", "notebook", "predictor"]
        rows = [(7, {"model": "M1", "notebook": "nb", "predictor": "pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns))
        assert "<td>7</td>" in html

    def test_custom_index_name(self):
        """A custom index name is used instead of 'rank'."""
        columns = ["model", "notebook", "predictor"]
        rows = [(1, {"model": "M1", "notebook": "nb", "predictor": "pred"})]
        html = _build_leaderboard_table(self._make_df(rows, columns, index_name="position"))
        assert "<th>position</th>" in html
        assert "<th>rank</th>" not in html


class TestBuildLeaderboardHtml:
    """Tests for _build_leaderboard_html."""

    def test_all_placeholders_replaced(self, template_path):
        """No placeholder tokens remain after substitution."""
        html = _build_leaderboard_html(
            template_path=template_path,
            table_html="<table></table>",
            eval_metric="rmse",
            best_model_name="BestModel",
            num_models=3,
        )
        assert "__TABLE_HTML__" not in html
        assert "__NUM_MODELS__" not in html
        assert "__EVAL_METRIC__" not in html
        assert "__BEST_MODEL_NAME__" not in html

    def test_values_appear_in_output(self, template_path):
        """Substituted values are present in the rendered HTML."""
        html = _build_leaderboard_html(
            template_path=template_path,
            table_html="<table>MY_TABLE</table>",
            eval_metric="accuracy",
            best_model_name="TopModel",
            num_models=5,
        )
        assert "MY_TABLE" in html
        assert "accuracy" in html
        assert "TopModel" in html
        assert "5" in html

    def test_output_is_complete_html_document(self, template_path):
        """Output contains standard HTML document markers."""
        html = _build_leaderboard_html(
            template_path=template_path,
            table_html="<table></table>",
            eval_metric="r2",
            best_model_name="M1",
            num_models=1,
        )
        assert "<!DOCTYPE html>" in html
        assert "<html" in html
        assert "</html>" in html

    def test_missing_template_raises(self, tmp_path):
        """FileNotFoundError is raised when the template path does not exist."""
        with pytest.raises(FileNotFoundError):
            _build_leaderboard_html(
                template_path=tmp_path / "nonexistent.html",
                table_html="<table></table>",
                eval_metric="rmse",
                best_model_name="M",
                num_models=1,
            )


class TestBuildTrainingProgress:
    """Tests for the training-step and elapsed-time views."""

    def test_includes_both_chart_views(self):
        """Request both views with the same score range and include both charts in the HTML."""
        history = {"Model A": [{"step": 1, "elapsed_seconds": 10, "value": 0.75}]}
        with mock.patch.object(
            leaderboard_utils,
            "_render_training_progress_chart",
            side_effect=['<img alt="Step chart">', '<img alt="Time chart">'],
        ) as render:
            html = leaderboard_utils._build_training_progress(history, metric="accuracy", lower_is_better=False)

        assert render.call_args_list == [
            mock.call(history, metric="accuracy", by_step=True, upper=1),
            mock.call(history, metric="accuracy", by_step=False, upper=1),
        ]
        assert '<figure class="training-progress-step"><img alt="Step chart">' in html
        assert '<figure class="training-progress-time"><img alt="Time chart">' in html

    def test_embeds_pngs_for_recorded_history(self):
        """Render both chart images directly from recorded tuning measurements."""
        pytest.importorskip("matplotlib")
        history = {
            "Model A": [
                {"step": 1, "elapsed_seconds": 30, "value": 2.5},
                {"step": 3, "elapsed_seconds": 120, "value": 1.5},
            ],
        }

        html = leaderboard_utils._build_training_progress(history, metric="RMSE", lower_is_better=True)

        assert html.count('src="data:image/png;base64,') == 2
        assert 'alt="Tuning RMSE by training step. Final scores: Model A: 1.5."' in html
        assert 'alt="Tuning RMSE by elapsed fit time (minutes). Final scores: Model A: 1.5."' in html
