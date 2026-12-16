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


ALARM = {'decision_valid': True, 'alarm_flag': True, 'state': 'DROWSY'}


def test_gpio_single_pin_steady_invalid_and_cleanup():
    fake = FakeGPIO()
    g = GPIOAlert(enabled=True, mode='steady', gpio=fake)
    assert fake.values == {29: 0}                      # one pin, starts LOW
    assert g.update(ALARM) and fake.values == {29: 1}
    g.update({'decision_valid': False, 'alarm_flag': True})
    assert fake.values == {29: 0}
    g.update(ALARM)
    g.close()
    assert fake.values == {29: 0} and fake.cleaned == [29]
    g.close()


def test_gpio_toggle_rhythm_starts_on_and_stops_low():
    fake = FakeGPIO()
    g = GPIOAlert(enabled=True, pin=32, mode='toggle', toggle_hz=2.0, gpio=fake, ticker=False)
    seen = [g.update(ALARM, now=t) for t in (10.0, 10.1, 10.24, 10.26, 10.49, 10.51, 10.76)]
    assert seen == [True, True, True, False, False, True, False]   # 0.25 s on / 0.25 s off
    assert fake.values == {32: 0}
    g.update({'decision_valid': True, 'alarm_flag': False, 'state': 'NORMAL'}, now=10.8)
    assert fake.values == {32: 0} and not g.level
    assert g.update(ALARM, now=20.0) and fake.values == {32: 1}  # a new alarm restarts ON
    g.close()


def test_gpio_ticker_toggles_without_new_frames():
    import time
    fake = FakeGPIO()
    g = GPIOAlert(enabled=True, mode='toggle', toggle_hz=5.0, gpio=fake)
    g.update(ALARM)
    levels = set()
    for _ in range(40):
        levels.add(fake.values[29])
        time.sleep(0.01)
    g.close()
    assert levels == {0, 1} and fake.values == {29: 0}


def test_gpio_warning_trigger_active_low_and_old_two_pin_config():
    fake = FakeGPIO()
    g = GPIOAlert(enabled=True, mode='steady', trigger='warning', active_high=False, gpio=fake)
    assert fake.values == {29: 1}                      # active-low: idle HIGH
    g.update({'decision_valid': True, 'alarm_flag': False, 'state': 'WARNING'})
    assert fake.values == {29: 0}
    g.close()
    fake = FakeGPIO()
    GPIOAlert(enabled=True, led_pin=29, buzzer_pin=31, mode='steady', gpio=fake).update(ALARM)
    assert fake.values == {29: 1, 31: 1}


@pytest.mark.parametrize('kwargs', [dict(pin=12), dict(pin=29, extra_pins=[29]), dict(mode='pwm'),
                                    dict(mode='toggle', toggle_hz=50), dict(trigger='always')])
def test_gpio_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        GPIOAlert(enabled=True, gpio=FakeGPIO(), **kwargs)


def test_gpio_disabled_never_touches_hardware():
    g = GPIOAlert(enabled=False)
    assert g.update(ALARM) and g.gpio is None
    g.close()


# ------------------------------------------------------------------ head tilt
from drowsy.head_tilt import HeadTiltMonitor, apply_head_tilt, eye_line_roll, roll_from_face_block


def test_eye_line_roll_sign():
    # driver's right outer corner (lm 33) is on the image left with an unmirrored camera
    assert eye_line_roll((200, 200), (300, 200)) == 0
    assert eye_line_roll((200, 200), (300, 260)) == pytest.approx(30.96, abs=0.01)   # left side lower
    assert eye_line_roll((200, 260), (300, 200)) == pytest.approx(-30.96, abs=0.01)
    assert eye_line_roll(None, (1, 1)) is None and eye_line_roll((1, 1), (1, 1)) is None


def test_head_tilt_hold_hysteresis_both_sides():
    h = HeadTiltMonitor()
    assert not h.update(30, 0)['alarm']
    assert h.update(-2, 100)['active'] is False       # back upright resets
    out = None
    for t in range(200, 1800, 100):
        out = h.update(-28, t)
    assert out['alarm'] and out['side'] == 'right' and out['duration_ms'] == 1500
    assert h.update(-20, 1800)['active']              # inside the hysteresis band: still tilted
    assert not h.update(-10, 1900)['active']
    for t in range(2000, 3600, 100):
        out = h.update(26, t)
    assert out['alarm'] and out['side'] == 'left'


def test_head_tilt_neutral_gap_invalid_and_disabled():
    h = HeadTiltMonitor(neutral_roll_deg=8)
    assert not h.update(30, 0)['active']              # 22 deg from neutral: below 25
    assert h.update(40, 100)['active']
    assert h.update(40, 2000)['duration_ms'] == 0     # a 1.9 s gap restarts the timer
    assert not h.update(float('nan'), 2100)['valid']
    assert not HeadTiltMonitor(enabled=False).update(60, 0)['active']
    with pytest.raises(ValueError):
        HeadTiltMonitor(enter_deg=10, exit_deg=20)


def test_apply_head_tilt_keeps_existing_alarm_type():
    invalid = dict(decision_valid=False, state=None, drowsiness_score=None, alarm_flag=False)
    out = apply_head_tilt(invalid, {'alarm': True})
    assert out['alarm_flag'] and out['alarm_type'] == 'HEAD_TILT' and out['drowsiness_score'] == 0.8
    eyes = dict(decision_valid=True, state='DROWSY', drowsiness_score=0.95, alarm_flag=True,
                alarm_type='EYE_CLOSURE')
    assert apply_head_tilt(eyes, {'alarm': True})['alarm_type'] == 'EYE_CLOSURE'
    assert apply_head_tilt(invalid, {'alarm': False}) is invalid


def test_roll_from_face_block_uses_outer_corners():
    face = {'face_valid': True, 'left_eye_pts': [[300, 230], [290, 220]],
            'right_eye_pts': [[200, 200], [210, 195]]}
    assert roll_from_face_block(face) == pytest.approx(16.7, abs=0.1)
    assert roll_from_face_block(dict(face, face_valid=False)) is None


def test_pipeline_head_tilt_alarm_from_live_roll_without_valid_face():
    from drowsy import config
    from drowsy.pipeline import DrowsinessPipeline
    from drowsy.replay import read_sg1_jsonl
    from drowsy.paths import resolve
    p = DrowsinessPipeline(config.load(overrides={'sg2': {'config': 'vendor/sg2/configs/backup.yaml'}}),
                           with_landmarks=False)
    r = next(read_sg1_jsonl(resolve('tests/data/mock_sg1_alert.jsonl')))
    r['face']['face_valid'] = False
    r['face']['head_pose'] = None
    r['head_roll_observation'] = 32.0
    for t in range(0, 1501, 250):
        r['timestamp_ms'] = t
        out = p.process_sg1_record(r)
    assert out['sg5']['alarm_type'] == 'HEAD_TILT' and out['head_tilt']['side'] == 'left'
    p.reset()
    assert not p.process_sg1_record(r)['head_tilt']['alarm']
    p.close()


# ------------------------------------------------------------ run.py mailbox
def test_mailbox_keeps_only_newest_or_everything():
    import run
    live = run.Mailbox(keep_all=False)
    for i in range(5):
        live.put(i)
    assert live.get() == 4 and live.skipped == 4 and live.get(timeout=0) is None
    save = run.Mailbox(keep_all=True)
    for i in range(3):
        save.put(i)
    save.close()
    assert [save.get() for _ in range(3)] == [0, 1, 2] and save.finished()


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


def test_landmark_input_format_and_scale(monkeypatch):
    pytest.importorskip('mediapipe')
    import numpy as np
    from drowsy import landmarks
    monkeypatch.setattr(landmarks.vision.FaceLandmarker, 'create_from_options', lambda options: object())
    gpu = landmarks.LandmarkStage('unused.task', delegate='gpu')
    cpu = landmarks.LandmarkStage('unused.task', delegate='cpu')
    assert gpu.rgba and not cpu.rgba                  # auto: RGBA only for the GPU
    frame = np.zeros((480, 640, 3), np.uint8)
    assert gpu._mp_image(frame).image_format == landmarks.mp.ImageFormat.SRGBA
    small = landmarks.LandmarkStage('unused.task', input_scale=0.5)._mp_image(frame)
    assert (small.width, small.height) == (320, 240)
    for bad in (dict(input_format='bgr'), dict(input_scale=0.1), dict(input_scale=1.5)):
        with pytest.raises(ValueError):
            landmarks.LandmarkStage('unused.task', **bad)


def test_gpio_hides_only_the_dev_mem_pinmux_warning():
    import warnings
    class WarnGPIO(FakeGPIO):
        def setup(self, pin, direction, initial):
            warnings.warn('Could not open /dev/mem for pinmux check. If you want pinmux checks, ...', UserWarning)
            warnings.warn('some other GPIO warning', UserWarning)
            super().setup(pin, direction, initial)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        GPIOAlert(enabled=True, mode='steady', gpio=WarnGPIO()).close()
    assert [str(w.message) for w in seen] == ['some other GPIO warning']


# ------------------------------------------------------------ countdown to NORMAL
def _drowsy_pipeline():
    from drowsy import config
    from drowsy.pipeline import DrowsinessPipeline
    from drowsy.replay import read_sg1_jsonl
    from drowsy.paths import resolve
    p = DrowsinessPipeline(config.load(overrides={'sg2': {'config': 'vendor/sg2/configs/backup.yaml'}}),
                           with_landmarks=False)
    for r in read_sg1_jsonl(resolve('tests/data/mock_sg1_drowsy.jsonl')):
        out = p.process_sg1_record(r)
        if out['sg5']['alarm_flag']:
            return p, out
    raise AssertionError('mock drowsy stream never alarmed')


def test_countdown_matches_what_really_happens():
    from drowsy.recovery import ALERT_FRAME
    from drowsy.recovery import seconds_to_normal
    p, out = _drowsy_pipeline()
    secs = seconds_to_normal(p.sg4, p.sg5, out['sg4']['timestamp_ms'])   # SG4-window part
    assert out['recovery']['sg5_state'] == 'DROWSY' and secs is not None and 0 < secs <= 35
    # now feed the REAL SG4/SG5 alert frames and see when it actually clears
    t0 = t = out['sg4']['timestamp_ms']
    while True:
        t += 200
        d = p.sg5(p.sg4.update(dict(ALERT_FRAME, frame_id=None, timestamp_ms=t)))
        if d['decision_valid'] and d['state'] == 'NORMAL':
            break
        assert t - t0 < 40000
    assert (t - t0) / 1000.0 == pytest.approx(secs, abs=0.21)
    p.close()


def test_countdown_does_not_touch_real_state_and_counts_down():
    import copy
    from drowsy.recovery import RecoveryTimer
    p, out = _drowsy_pipeline()
    before = copy.deepcopy(p.sg4.__dict__['_last_output'])
    timer = RecoveryTimer(p.sg5, refresh_ms=500)
    d = p.sg5(out['sg4'])
    ts = out['sg4']['timestamp_ms']
    a = timer.update(p.sg4, d, ts)
    b = timer.update(p.sg4, d, ts + 300)          # no new simulation: just counts down
    assert b == pytest.approx(a - 0.3, abs=1e-6)
    assert p.sg4.__dict__['_last_output'] == before
    assert timer.update(p.sg4, dict(d, state='NORMAL'), ts + 400) is None
    p.close()


def test_recovery_text_for_each_state():
    from drowsy.display import recovery_text
    assert recovery_text({'sg5_state': 'NORMAL', 'seconds_to_normal': None}) is None
    assert recovery_text({'sg5_state': 'DROWSY', 'seconds_to_normal': 12.2})[0] == 'NORMAL IN 13 s'
    assert recovery_text({'sg5_state': 'WARNING', 'seconds_to_normal': 4.0})[0] == 'NORMAL IN 4 s'
    assert recovery_text({'sg5_state': 'DROWSY', 'seconds_to_normal': None})[0] == 'NORMAL IN >35 s'
    assert recovery_text({'head_down': True, 'sg5_state': 'DROWSY'})[0] == 'RAISE YOUR HEAD'
    assert recovery_text({'head_tilt': True, 'sg5_state': None})[0] == 'STRAIGHTEN YOUR HEAD'



def test_alert_returns_to_normal_after_12_s_of_alert_behaviour():
    from drowsy.replay import read_sg1_jsonl
    from drowsy.paths import resolve
    p, out = _drowsy_pipeline()
    assert out['recovery']['seconds_to_normal'] <= 12.0
    t0 = out['sg1']['timestamp_ms']
    alert = list(read_sg1_jsonl(resolve('tests/data/mock_sg1_alert.jsonl')))
    shown, cleared = [], None
    for k, r in enumerate(alert):
        r = dict(r, timestamp_ms=t0 + 33 * (k + 1), frame_id=100000 + k)
        res = p.process_sg1_record(r)
        if res['recovery']['seconds_to_normal'] is not None:
            shown.append(res['recovery']['seconds_to_normal'])
        if res['sg5']['decision_valid'] and res['sg5']['state'] == 'NORMAL':
            cleared = (r['timestamp_ms'] - t0) / 1000.0
            assert not res['sg5']['alarm_flag']
            break
    assert cleared is not None and 11.0 <= cleared <= 13.5
    assert max(shown) <= 12.0 and shown == sorted(shown, reverse=True)   # only counts down
    p.close()


def test_alert_release_new_sign_restarts_and_zero_disables():
    from drowsy.recovery import AlertRelease
    drowsy = {'decision_valid': True, 'state': 'DROWSY', 'alarm_flag': True, 'alarm_type': 'DROWSINESS'}
    open_eyes = {'eyes_valid': True, 'eyes_closed': False, 'yawn_prob': 0.1}
    closed = {'eyes_valid': True, 'eyes_closed': True, 'yawn_prob': 0.1}
    r = AlertRelease(release_after_s=12)
    assert r.update(open_eyes, drowsy, 0)[1] == 12.0
    assert r.update(open_eyes, drowsy, 6000)[1] == 6.0
    for t in range(6100, 6800, 100):             # a 0.7 s closure = a new sign
        r.update(closed, drowsy, t)
    d, left = r.update(open_eyes, drowsy, 7000)
    assert d['state'] == 'DROWSY' and left == pytest.approx(11.7)   # last closed frame at 6.7 s
    d, left = r.update(open_eyes, drowsy, 18700)
    assert d['state'] == 'NORMAL' and not d['alarm_flag'] and left is None
    blink = AlertRelease(release_after_s=12)
    blink.update(open_eyes, drowsy, 0)
    blink.update(closed, drowsy, 200)            # 0.2 s blink is not a sign
    assert blink.update(open_eyes, drowsy, 12000)[0]['state'] == 'NORMAL'
    off = AlertRelease(release_after_s=0)
    assert off.update(open_eyes, drowsy, 99999) == (drowsy, None)
