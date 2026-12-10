import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "services" / "tts_alert_rules.py"


def _rules():
    spec = importlib.util.spec_from_file_location("tts_alert_rules_under_test", RULES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _thresholds():
    return (0.08, 3.8, 0.78)


def test_missing_quality_metrics_do_not_create_false_alerts():
    assert _rules().should_alert({"status": "pass"}, *_thresholds()) is False


def test_every_quality_threshold_can_trigger_an_alert():
    rules = _rules()
    assert rules.should_alert({"wer": 0.2}, *_thresholds()) is True
    assert rules.should_alert({"dnsmos": {"overall": 2.0}}, *_thresholds()) is True
    assert rules.should_alert({"speaker_similarity": 0.4}, *_thresholds()) is True


def test_rejected_results_still_alert():
    assert _rules().should_alert({"status": "reject"}, *_thresholds()) is True
