"""Head-pitch persistence, independent fusion, and output lifecycle regression tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from drowsy.head_down import HeadDownMonitor, apply_head_down
from drowsy.gpio_alert import GPIOAlert


def test_head_down_hold_hysteresis_and_recovery():
    h = HeadDownMonitor()
    assert not h.update({'pitch_deg': -25}, 0)['alarm']
    for t in (250, 500, 750):
        assert not h.update({'pitch_deg': -18}, t)['alarm']
    assert h.update({'pitch_deg': -18}, 1000)['alarm']
    assert not h.update({'pitch_deg': -10}, 1100)['active']


@pytest.mark.parametrize('pose', [None, {'pitch_deg': float('nan')}, {'pitch_deg': float('inf')}])
def test_invalid_pose_resets_duration(pose):
    h = HeadDownMonitor()
    h.update({'pitch_deg': -30}, 0)
    assert not h.update(pose, 200)['valid']
    assert h.update({'pitch_deg': -30}, 400)['duration_ms'] == 0


def test_gaps_and_reversed_timestamps_reset():
    h = HeadDownMonitor()
    h.update({'pitch_deg': -30}, 0)
    assert h.update({'pitch_deg': -30}, 2000)['duration_ms'] == 0
    assert h.update({'pitch_deg': -30}, 1000)['duration_ms'] == 0


def test_upright_offset_and_upward_pitch():
    h = HeadDownMonitor(neutral_pitch_deg=-10)
    assert not h.update({'pitch_deg': -10}, 0)['active']
    assert not h.update({'pitch_deg': 30}, 100)['active']
    assert h.update({'pitch_deg': -35}, 200)['active']


def test_disabled():
    assert not HeadDownMonitor(enabled=False).update({'pitch_deg': -40}, 0)['active']


def test_alarm_independent_of_sg4_warmup():
    invalid = dict(decision_valid=False, state=None, drowsiness_score=None, alarm_flag=False)
    out = apply_head_down(invalid, {'alarm': True})
    assert out['decision_valid'] and out['alarm_flag'] and out['alarm_type'] == 'HEAD_DOWN'
    assert invalid['state'] is None


class FakeGPIO:
    BOARD, OUT, LOW, HIGH = 'BOARD', 'OUT', 0, 1
    def __init__(self):
        self.values, self.cleaned = {}, []
    def setmode(self, mode):
        assert mode == self.BOARD
    def setup(self, pin, direction, initial):
        self.values[pin] = initial
    def output(self, pin, value):
        self.values[pin] = value
    def cleanup(self, pins):
        self.cleaned = list(pins)


def test_gpio_alarm_invalid_and_cleanup():
    fake = FakeGPIO()
    g = GPIOAlert(enabled=True, gpio=fake)
    assert fake.values == {29: 0, 31: 0}
    g.update({'decision_valid': True, 'alarm_flag': True})
    assert fake.values == {29: 1, 31: 1}
    g.update({'decision_valid': False, 'alarm_flag': True})
    assert fake.values == {29: 0, 31: 0}
    g.update({'decision_valid': True, 'alarm_flag': True})
    g.close()
    assert fake.values == {29: 0, 31: 0} and fake.cleaned == [29, 31]
    g.close()


def test_pipeline_head_down_without_valid_eye_rois():
    from drowsy import config
    from drowsy.pipeline import DrowsinessPipeline
    from drowsy.replay import read_sg1_jsonl
    from drowsy.paths import resolve
    p = DrowsinessPipeline(config.load(overrides={'sg2': {'config': 'vendor/sg2/configs/backup.yaml'}}),
                           with_landmarks=False)
    r = next(read_sg1_jsonl(resolve('tests/data/mock_sg1_alert.jsonl')))
    r['face']['face_valid'] = False
    r['face']['head_pose'] = None
    r['head_pose_observation'] = {'pitch_deg': -30}
    for t in range(0, 1001, 250):
        r['timestamp_ms'] = t
        out = p.process_sg1_record(r)
    assert out['sg5']['alarm_type'] == 'HEAD_DOWN'
    p.reset()
    assert not p.process_sg1_record(r)['head_down']['alarm']
    p.close()


def test_gpu_request_is_explicit_and_failure_does_not_fallback(monkeypatch):
    pytest.importorskip('mediapipe')
    from drowsy import landmarks
    calls = []
    def fail(options):
        calls.append(options.base_options.delegate)
        raise RuntimeError('GPU disabled in build')
    monkeypatch.setattr(landmarks.vision.FaceLandmarker, 'create_from_options', fail)
    with pytest.raises(RuntimeError, match='No CPU fallback') as error:
        landmarks.LandmarkStage('unused.task', delegate='gpu')
    assert calls == [landmarks.mp_python.BaseOptions.Delegate.GPU]
    assert 'GPU disabled' in str(error.value.__cause__)
    with pytest.raises(ValueError, match='cpu or gpu'):
        landmarks.LandmarkStage('unused.task', delegate='gup')
