"""Whisper engines (#3): faster-whisper on the CPU, mlx-whisper on the Apple GPU. The engines are the boundary
(replaced here); the choice, the model download and the row shaping are real."""
import sys
import types
import wave

import numpy as np
import pytest

from watch_core import speech


@pytest.mark.parametrize("asked, gpu, used", [
    ("auto", True, "mlx"), ("auto", False, "cpu"),
    ("mlx", True, "mlx"), ("mlx", False, "cpu"),   # asked where it cannot run: the CPU, with a log line
    ("cpu", True, "cpu"),
])
def test_pick_engine(monkeypatch, asked, gpu, used):
    monkeypatch.setattr(speech, "mlx_available", lambda: gpu)
    assert speech.pick_engine(asked) == used


def test_mlx_rows_shape_words_and_blanks():
    result = {"segments": [
        {"start": 0.0, "end": 2.04, "text": " Hey guys, Luma here.",
         "words": [{"start": 0.0, "end": 0.31, "word": " Hey"}, {"start": 0.31, "end": 0.6, "word": " guys,"}]},
        {"start": 2.04, "end": 3.0, "text": "  "},
    ]}
    assert speech.mlx_rows(result) == [{"start": 0.0, "end": 2.0, "text": "Hey guys, Luma here."}]
    assert speech.mlx_rows(result, words=True)[0]["words"] == [(0.0, 0.31, " Hey"), (0.31, 0.6, " guys,")]
    assert speech.mlx_rows({}) == []


def test_read_wav(tmp_path):
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.array([0, 16384, -32768], dtype=np.int16).tobytes())
    assert speech.read_wav(p).tolist() == [0.0, 0.5, -1.0]


def test_mlx_model_downloads_each_file_once(tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "MODELS", tmp_path)
    got = []
    monkeypatch.setattr(speech, "download", lambda url, dst: (got.append(url), dst.write_text("x")))
    d = speech.mlx_model("small")
    speech.mlx_model("small")
    assert d == tmp_path / "whisper-small-mlx"
    assert got == ["https://huggingface.co/mlx-community/whisper-small-mlx/resolve/main/config.json",
                   "https://huggingface.co/mlx-community/whisper-small-mlx/resolve/main/weights.npz"]


def rows(*spans):
    return [{"start": s, "end": e, "text": f"t{s}"} for s, e in spans]


def test_keep_speech_drops_rows_outside_the_voice():
    # 9jGxn1jZQxk on the GPU: mlx-whisper has no VAD and wrote "Whoo !!!" and lines of "වවවව" over music
    spans = [(10.0, 20.0), (40.0, 45.0)]
    assert speech.keep_speech(rows((0, 8), (9, 12), (25, 38), (44, 50)), spans) == rows((9, 12), (44, 50))
    assert speech.keep_speech(rows((0, 8)), []) == []


def test_speech_spans_from_samples_in_seconds(monkeypatch):
    fake_vad = types.SimpleNamespace(VadOptions=lambda **kw: kw,
                                     get_speech_timestamps=lambda audio, opts: [{"start": 16000, "end": 48000}])
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", fake_vad)
    assert speech.speech_spans(np.zeros(64000, dtype=np.float32)) == [(1.0, 3.0)]


def test_transcribe_on_mlx_passes_language_prompt_and_samples(tmp_path, monkeypatch):
    seen = {}

    def fake_transcribe(audio, **kw):
        seen.update(kw, audio=audio)
        return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": " hi"}]}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=fake_transcribe))
    monkeypatch.setattr(speech, "mlx_available", lambda: True)
    monkeypatch.setattr(speech, "mlx_model", lambda m: tmp_path / f"whisper-{m}-mlx")
    monkeypatch.setattr(speech, "read_wav", lambda w: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(speech, "speech_spans", lambda audio: [(0.5, 0.9)])
    lang, got = speech.transcribe(tmp_path / "a.wav", "small", "en", prompt="Duplicant")
    assert (lang, got) == ("en", [{"start": 0.0, "end": 1.0, "text": "hi"}])
    assert seen["path_or_hf_repo"] == str(tmp_path / "whisper-small-mlx")
    assert (seen["language"], seen["initial_prompt"], seen["word_timestamps"]) == ("en", "Duplicant", False)
    assert seen["audio"].dtype == np.float32


def test_transcribe_on_mlx_without_voice_is_empty(tmp_path, monkeypatch):
    called = []
    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=lambda *a, **k: called.append(1)))
    monkeypatch.setattr(speech, "mlx_available", lambda: True)
    monkeypatch.setattr(speech, "read_wav", lambda w: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(speech, "speech_spans", lambda audio: [])
    assert speech.transcribe(tmp_path / "a.wav", "small", None)[1] == []
    assert called == []   # no voice: the model is not even loaded
