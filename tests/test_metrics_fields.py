
import re

from evaluation.schemas import GenerationMetrics

DERIVED = {"success_rate", "duration_seconds", "start_time", "end_time"}
SOURCE = "evaluation/dataset_builder.py"
ASSIGNMENT = re.compile(r"self\.metrics\.(\w+)\s*(?:\[[^\]]*\])?\s*(?:=|\+=)")

def _assigned_fields() -> set:
    """Fields assigned in LIVE code.

    Comments are stripped first. Without that, a commented-out assignment left
    behind by a refactor satisfies the test while the real write is gone - which
    is exactly what dataset_builder.py:773-774 did for rejection_reasons and
    score_histogram.
    """

    with open(SOURCE, encoding='utf-8') as f:
        live = "\n".join(
            line for line in f.read().splitlines()
            if not line.strip().startswith("#")
        )
    return set(ASSIGNMENT.findall(live))


def test_every_assigned_metrics_is_declared():
    """Pydantic raises on assignment to an undeclared field, mid-run, after the
    LLM spend. This is the cheap way to find it."""
    undeclared = _assigned_fields() - set(GenerationMetrics.model_fields)
    assert not undeclared, f"assigned but not declared: {sorted(undeclared)}"


def test_every_declared_metrics_is_written():
    """A declared-but-never-assigned counter publishes as 0 in metadata.json,
    indistinguishable from a real zero."""
    declared = set(GenerationMetrics.model_fields) - DERIVED
    missing = declared - _assigned_fields()
    assert not missing, f"declared but never assigned: {sorted(missing)}"


def test_subscript_assignment_is_recognised():
    """rejection_reasons and score_histogram are only ever written as
    self.metrics.X[key] = ... in _validate_batch. A pattern that stops at the
    field name misses them, and the two tests above then pass on whatever
    commented-out plain assignments happen to be left in the file."""
    found = ASSIGNMENT.findall("    self.metrics.rejection_reasons[tag] = 1")
    assert found == ["rejection_reasons"]


def test_comments_do_not_satisfy_the_guard():
    """Regression guard on the guard. If _assigned_fields stops stripping
    comments, a field that appears only inside a comment would be reported as
    written, and the suite would go green on a metric nothing records."""
    assert "not_a_real_field" not in _assigned_fields()
    assert ASSIGNMENT.findall("self.metrics.not_a_real_field = 1") == ["not_a_real_field"]

