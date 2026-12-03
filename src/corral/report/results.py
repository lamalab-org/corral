import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from corral.evaluation import EvaluationResult
from corral.report.logging import event, logger
from corral.report.metrics.base import Metric, TaskMetric

DEFAULT_TOOL_VERBOSITY = "brief"


def _mask_credential(value: Any, credential: str) -> Any:
    """Mask a credential in report text, including nested tool output."""
    if isinstance(value, str):
        return value.replace(credential, "********")
    if isinstance(value, dict):
        return {
            _mask_credential(key, credential): _mask_credential(item, credential)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_mask_credential(item, credential) for item in value]
    return value


@dataclass
class TaskTrialResult:
    """Result of a single trail in a task"""

    task_id: str
    trial_id: str
    score: float | None
    state: dict[str, Any]  # TODO replace Any with specific types
    tool_statistics: dict[str, Any]  # TODO replace Any with specific types
    output: dict[str, Any] | None = None
    evaluation: EvaluationResult | None = None
    evaluation_error: str | None = None
    messages: list[dict[str, Any]] | None = None  # Agent messages (verbose only)
    duration: float | None = None
    token_usage: dict[str, int] | None = None
    error_message: str | None = None
    surrendered: bool = False

    @property
    def success(self) -> bool | None:
        """Whether the external evaluation passed for reporting purposes."""
        if self.score is None:
            return None
        return self.score > 0 and self.error_message is None and not self.surrendered

    @property
    def output_ready(self) -> bool:
        """Whether downstream execution may consume this runtime output."""
        return (
            self.output is not None
            and self.error_message is None
            and not self.surrendered
        )

    @property
    def tool_execution_duration(self) -> float:
        """Total tool execution duration for this trial"""
        duration = 0.0
        if "tool_calls" in self.tool_statistics:
            for tool_call in self.tool_statistics["tool_calls"]:
                if tool_call.get("duration") is not None:
                    duration += tool_call["duration"]
        return duration


@dataclass
class TaskTrialResults:
    """Collection of results of trials for a single task"""

    task_id: str
    trials: list[TaskTrialResult] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """
    This class provides methods for calculating various metrics about benchmark performance.

    Attributes:
        task_results: dictionary mapping task IDs to their trial results
        k: The k value(s) to use for pass@k and pass^k calculations.
           Can be a single int or a list of ints.
        total_duration: Total duration of the benchmark run
        verbosity: Verbosity level of tool description
        metrics: Explicit list of metrics to use. If None, uses default metrics.
                 Using explicit metrics is recommended for clarity and visibility.
        metric_registry: MetricRegistry instance. If None, creates an instance-level
                        registry (recommended). Pass a shared registry to share metrics
                        across multiple BenchmarkResult instances.
    """

    task_results: dict[str, TaskTrialResults]
    k: list[int] = field(default_factory=lambda: [5])
    total_duration: float | None = None
    verbosity: str = DEFAULT_TOOL_VERBOSITY
    verbose: bool = False  # Whether to include messages and tool_calls in report
    metrics: list[Metric] | None = None  # Explicit metrics list
    metadata: dict[str, Any] = field(default_factory=dict)
    metric_registry: Any = (
        None  # Instance-level by default, Any to avoid circular import
    )

    def __post_init__(self):
        """Initialize metric system with instance-level registry."""
        # Import here to avoid circular dependency
        from corral.report.metrics import get_default_metrics
        from corral.report.metrics.registry import MetricRegistry

        # Create instance-level registry by default (no global state)
        if self.metric_registry is None:
            self.metric_registry = MetricRegistry()

        # Determine which metrics to use
        if self.metrics is not None:
            # Explicit metrics provided - use them
            metrics_to_register = self.metrics
        else:
            # No explicit metrics - use defaults (backward compatible)
            metrics_to_register = get_default_metrics(k_values=self.k)

        # Register metrics to this instance's registry
        for metric in metrics_to_register:
            try:
                self.metric_registry.register(metric)
            except ValueError:
                # Metric already registered, skip it
                logger.debug(
                    f"Metric '{metric.metadata.name}' already registered, skipping"
                )

        # Log what metrics are active for visibility
        metric_names = sorted(
            [m.metadata.name for m in self.metric_registry.list_all()]
        )
        logger.debug(
            f"BenchmarkResult initialized with {len(metric_names)} metrics: "
            f"{', '.join(metric_names)}"
        )

    @property
    def all_task_ids(self) -> set[str]:
        """Get all task_ids in the benchmark.

        This property makes BenchmarkResult satisfy the MetricContext protocol.

        Returns:
            Set of unique task IDs
        """
        return set(self.task_results.keys())

    def get_task_trials(self, task_id: str) -> TaskTrialResults | None:
        """Get trial results for a specific task.

        This method makes BenchmarkResult satisfy the MetricContext protocol.

        Args:
            task_id: The task identifier

        Returns:
            TaskTrialResults for the task, or None if not found
        """
        return self.task_results.get(task_id)

    @property
    def total_tasks(self) -> int:
        """Get number of unique tasks in the benchmark"""
        return len(self.task_results)

    @property
    def all_results(self) -> list[TaskTrialResult]:
        """Get a flat list of all individual trails across all tasks"""
        return [
            result
            for task_trials in self.task_results.values()
            for result in task_trials.trials
        ]

    # Metric Calculation Methods
    def calculate_metrics(
        self, metrics_to_calculate: list[str] | None = None
    ) -> dict[str, Any]:
        """Calculate metrics using the registry.

        Args:
            metrics_to_calculate: Optional list of metric names to calculate.
                                 If None, calculates all registered metrics.

        Returns:
            Dictionary mapping metric names to their calculated values.
        """
        # `parallel=True` only *allows* a process pool; the registry falls back
        # to sequential unless the metrics' combined estimated cost clears the
        # threshold. The default metric set is all cheap in-memory reductions,
        # so this stays sequential and avoids the pool's spawn + pickling tax.
        return self.metric_registry.calculate_all(
            benchmark_result=self, enabled_only=metrics_to_calculate, parallel=True
        )

    def _prepare_report_data(self, calculated_metrics: dict[str, Any]) -> dict:
        """
        Prepare report data for JSON export.
        Uses metric registry for calculating metrics.

        Args:
            calculated_metrics: Pre-calculated metrics dictionary

        Returns:
            Dictionary containing all report data ready for JSON export
        """
        # Map registry metric results to report format
        report_data = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metadata": dict(self.metadata),
            "metrics": {},
        }

        # Add all metrics to the report (sorted alphabetically by display name)
        sorted_metrics = []
        for metric_name, metric_value in calculated_metrics.items():
            # Get display name from registry if available
            try:
                metric_obj = self.metric_registry.get(metric_name)
                display_name = metric_obj.metadata.display_name
            except KeyError:
                display_name = metric_name

            # Skip metrics that are dictionaries with task IDs as keys (task-level breakdowns)
            if isinstance(metric_value, dict) and any(
                task_id in metric_value for task_id in self.all_task_ids
            ):
                logger.debug(
                    f"Skipping task-level metric '{display_name}' from top-level metrics section"
                )
                continue

            sorted_metrics.append((display_name, metric_value))

        # Sort by display name and add to report
        for display_name, metric_value in sorted(sorted_metrics, key=lambda x: x[0]):
            report_data["metrics"][display_name] = metric_value

        # Add non-metric fields
        report_data["metrics"]["tool_verbosity"] = self.verbosity
        if self.total_duration:
            report_data["metrics"]["total_benchmark_duration"] = self.total_duration

        report_data["task_results"] = {}

        # Add task-specific results (sorted by task_id)
        for task_id in sorted(self.all_task_ids):
            # Add trials information directly to the task results
            trials_data = []
            for trial in self.task_results[task_id].trials:
                trial_data = {
                    "trial_id": trial.trial_id,
                    "score": trial.score,
                    "output": trial.output,
                    "evaluation": (
                        trial.evaluation.model_dump(mode="json")
                        if trial.evaluation is not None
                        else None
                    ),
                    "evaluation_error": trial.evaluation_error,
                    "error_message": trial.error_message,
                    "success": trial.success,
                    "surrendered": trial.surrendered,
                    "tool_execution_duration": trial.tool_execution_duration,
                }

                # Add duration if available
                if trial.duration is not None:
                    trial_data["duration"] = trial.duration

                # Add token usage if available
                if trial.token_usage is not None:
                    trial_data["token_usage"] = trial.token_usage

                # Add messages if available (verbose mode only)
                if self.verbose and trial.messages is not None:
                    trial_data["messages"] = [
                        dict(message) for message in trial.messages
                    ]

                # Add tool calls data if available (verbose mode only)
                if self.verbose and "tool_calls" in trial.tool_statistics:
                    trial_data["tool_calls"] = [
                        {
                            "tool_name": tool_call["tool_name"],
                            "arguments": tool_call["arguments"],
                            "result": tool_call["result"],
                            "status": tool_call["status"],
                            "error_message": tool_call.get("error_message"),
                            "duration": tool_call.get("duration"),
                            "timestamp": tool_call.get("timestamp"),
                        }
                        for tool_call in trial.tool_statistics["tool_calls"]
                    ]

                # Add other tool statistics
                trial_data.update(
                    {
                        stat_key: stat_value
                        for stat_key, stat_value in trial.tool_statistics.items()
                        if stat_key != "tool_calls"
                    }
                )

                trials_data.append(trial_data)

            # Build task result data using registry metrics
            task_result_data = {
                "trials": trials_data,
            }

            # Add all task-level metrics from registry (sorted alphabetically)
            all_metrics = self.metric_registry.list_all()
            task_metrics_to_add = []
            for metric in all_metrics:
                # Check if it's a TaskMetric
                if isinstance(metric, TaskMetric):
                    metric_name = metric.metadata.name
                    display_name = metric.metadata.display_name
                    try:
                        value = metric.calculate_for_task(self, task_id)
                        task_metrics_to_add.append((display_name, value))
                    except Exception as e:
                        logger.warning(
                            f"Error calculating {metric_name} for {task_id}: {e}"
                        )

            # Sort task-level metrics by display name and add to task_result_data
            task_result_data.update(
                dict(sorted(task_metrics_to_add, key=lambda x: x[0]))
            )

            report_data["task_results"][task_id] = task_result_data

        for name in ("MP_API_KEY", "PMG_MAPI_KEY"):
            if credential := os.getenv(name):
                report_data = _mask_credential(report_data, credential)
        return report_data

    def _build_summary_string(self, calculated_metrics: dict[str, Any]) -> str:
        """Build summary string using metrics from registry.

        Args:
            calculated_metrics: Pre-calculated metrics dictionary
        """
        lines = []

        # Add header
        lines.append("BENCHMARK RESULTS")
        lines.append("")

        # Add non-metric header info
        if "total_tasks" in calculated_metrics:
            lines.append(f"Total Tasks: {calculated_metrics['total_tasks']}")
        if self.verbosity:
            lines.append(f"Tool Verbosity: {self.verbosity}")

        # Prepare metrics for sorting
        metrics_for_summary = []
        for metric_name, metric_value in calculated_metrics.items():
            if metric_name == "total_tasks":  # Already shown
                continue

            # Get display name from registry metadata
            try:
                metric_obj = self.metric_registry.get(metric_name)
                display_name = metric_obj.metadata.display_name
            except KeyError:
                # Fallback to metric name if not in registry
                display_name = metric_name

            metrics_for_summary.append((display_name, metric_value))

        # Add all metrics dynamically (sorted alphabetically by display name)
        for display_name, metric_value in sorted(
            metrics_for_summary, key=lambda x: x[0]
        ):
            # Handle dict values specially
            if isinstance(metric_value, dict):
                # Add rows for each key-value pair in the dict (sorted)
                for key, val in sorted(metric_value.items(), key=lambda x: str(x[0])):
                    if isinstance(val, dict):
                        # Nested dict - add sub-rows (sorted)
                        for sub_key, sub_val in sorted(
                            val.items(), key=lambda x: str(x[0])
                        ):
                            lines.append(f"{display_name}.{key}.{sub_key}: {sub_val}")
                    else:
                        lines.append(f"{display_name}.{key}: {val}")
            else:
                # Simple value - format and add
                lines.append(
                    f"{display_name}: {self._format_metric_value(metric_value)}"
                )

            lines.append("")  # Empty line between metrics

        return "\n".join(lines)

    def _format_metric_value(self, value: Any) -> str:
        """Format a metric value for display (non-dict values only)."""
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    def _display_console_report(self, calculated_metrics: dict[str, Any]) -> None:
        """
        Display benchmark results to console.

        Args:
            calculated_metrics: Pre-calculated metrics dictionary
        """
        summary_string = self._build_summary_string(calculated_metrics)
        Console().print(summary_string)

    def generate_report(self, report_path: str | None = None) -> None:
        """
        Display and optionally save a detailed report of the benchmark results.
        Shows overall metrics and detailed per-task tables including trial IDs.

        Args:
            report_path: Optional path to save the report. If provided, saves as JSON.
        """
        # Calculate all metrics once
        calculated_metrics = self.calculate_metrics()

        # Save JSON report if path is provided
        if report_path:
            report_data = self._prepare_report_data(calculated_metrics)
            path = Path(report_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
            )
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(report_data, stream, indent=2, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            event(
                "INFO",
                "report.saved",
                subsystem="evaluation",
                path=str(path),
            )

        # Display report to console
        self._display_console_report(calculated_metrics)
        event("INFO", "report.generated", subsystem="evaluation")
