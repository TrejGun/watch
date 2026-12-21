"""Speech: local whisper transcript, and offline diarization (who speaks when; no token)."""
import re

from .util import MODELS, UA, http, log, words_per_minute

# whisper on music or silence returns a word or two, most often "you" (#14); speech runs 100+ words a minute
NO_SPEECH_WPM = 5
SILENCE_WORDS = {"", "you", "thank you", "thanks for watching", "music", "applause"}


def _plain(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s).lower().split())


def is_no_speech(rows, dur, prompt=None):
    """True when a whisper result is only its silence hallucinations or its prompt written back (on music
    whisper repeats the title it was given), or far too sparse for speech."""
    echo = _plain(prompt or "")
    if all(_plain(r["text"]) in SILENCE_WORDS or (echo and _plain(r["text"]) in echo) for r in rows):
        return True
    return dur > 0 and words_per_minute(rows, dur) < NO_SPEECH_WPM

SEG_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
           "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMB_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
           "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")


def whisper_prompt(hints, meta):
    """Words whisper should expect (#9): --hints, else the video's title; a local file's name says nothing."""
    if hints:
        return hints
    if meta.get("source") == "local":
        return None
    return meta.get("title") or None


ENGINES = ("auto", "cpu", "mlx")
# the same whisper weights converted for Apple's GPU; 9x faster than faster-whisper on the CPU of an M1 Max (#3)
MLX_URL = "https://huggingface.co/mlx-community/whisper-{model}-mlx/resolve/main/{file}"
MLX_FILES = ("config.json", "weights.npz")


def mlx_available():
    import importlib.util
    import platform
    return (platform.system() == "Darwin" and platform.machine() == "arm64"
            and importlib.util.find_spec("mlx_whisper") is not None)


def pick_engine(engine):
    """auto: the Apple GPU where there is one, else the CPU; mlx asked for where it cannot run falls back."""
    if engine == "cpu":
        return "cpu"
    if mlx_available():
        return "mlx"
    if engine == "mlx":
        log("mlx-whisper runs only on Apple Silicon with mlx-whisper installed; whisper on the CPU instead")
    return "cpu"


def download(url, dst):
    """Stream url to dst through a .part file (huggingface_hub's own client stalled here at 4 MB)."""
    import shutil
    import urllib.request
    part = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r, \
            open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dst)


def mlx_model(model):
    d = MODELS / f"whisper-{model}-mlx"
    d.mkdir(parents=True, exist_ok=True)
    for name in MLX_FILES:
        if not (d / name).exists():
            log(f"downloading mlx whisper {model}: {name} (once; ~480 MB for small)")
            download(MLX_URL.format(model=model, file=name), d / name)
    return d


def read_wav(wav):
    """16 kHz mono 16-bit wav -> float32 samples, so mlx-whisper needs no ffmpeg on PATH."""
    import wave
    import numpy as np
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def speech_spans(audio, sr=16000):
    """(start, end) seconds where Silero VAD (shipped with faster-whisper) hears a voice. mlx-whisper has no VAD
    of its own: over music it wrote "Whoo !!!" and lines of one repeated letter."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return [(t["start"] / sr, t["end"] / sr) for t in get_speech_timestamps(audio, VadOptions())]


def keep_speech(rows, spans):
    """Only the rows that overlap a voice span."""
    return [r for r in rows if any(r["start"] < e and r["end"] > s for s, e in spans)]


def mlx_rows(result, words=False):
    rows = []
    for s in result.get("segments") or []:
        r = {"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"].strip()}
        if words and s.get("words"):
            r["words"] = [(round(w["start"], 2), round(w["end"], 2), w["word"]) for w in s["words"]]
        if r["text"]:
            rows.append(r)
    return rows


def transcribe(wav, model, lang, words=False, prompt=None, engine="auto"):
    engine = pick_engine(engine)
    log(f"transcribing (whisper {model}, local, {'Apple GPU' if engine == 'mlx' else 'CPU'}; "
        f"first run downloads the model)" + (f"; hints: {prompt[:80]!r}" if prompt else ""))
    if engine == "mlx":
        audio = read_wav(wav)
        spans = speech_spans(audio)
        if not spans:
            return lang, []
        import mlx_whisper
        result = mlx_whisper.transcribe(audio, path_or_hf_repo=str(mlx_model(model)), language=lang,
                                        word_timestamps=words, initial_prompt=prompt, verbose=None)
        return result.get("language"), keep_speech(mlx_rows(result, words), spans)
    from faster_whisper import WhisperModel
    m = WhisperModel(model, compute_type="int8")
    segs, info = m.transcribe(str(wav), language=lang, vad_filter=True, word_timestamps=words,
                              initial_prompt=prompt)
    rows = []
    for s in segs:
        r = {"start": round(s.start, 1), "end": round(s.end, 1), "text": s.text.strip()}
        if words and s.words:
            r["words"] = [(round(w.start, 2), round(w.end, 2), w.word) for w in s.words]
        rows.append(r)
    return info.language, rows


def diar_models():
    import tarfile
    MODELS.mkdir(parents=True, exist_ok=True)
    seg = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    if not seg.exists():
        log("downloading speaker-segmentation model (~6 MB, once)")
        tb = MODELS / "seg.tar.bz2"
        tb.write_bytes(http(SEG_URL))
        with tarfile.open(tb) as t:
            t.extractall(MODELS)
        tb.unlink()
    emb = MODELS / EMB_URL.rsplit("/", 1)[1]
    if not emb.exists():
        log("downloading speaker-embedding model (~40 MB, once)")
        emb.write_bytes(http(EMB_URL))
    return seg, emb


def diarize(wav, speakers, threshold=0.5):
    import wave
    import numpy as np
    import sherpa_onnx
    seg, emb = diar_models()
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb)),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speakers, threshold=threshold),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise RuntimeError("bad diarization config")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    log(f"diarizing ({'auto' if speakers < 0 else speakers} speakers)")
    res = sd.process(audio).sort_by_start_time()
    return [(r.start, r.end, r.speaker) for r in res]


def overlap_speaker(a, b, turns):
    """The speaker of the turn that overlaps [a, b] most, or None."""
    best, top = None, 0.0
    for x, y, spk in turns:
        ov = min(b, y) - max(a, x)
        if ov > top:
            best, top = spk, ov
    return best


def who(a, b, turns):
    """Speaker of a word: the turn that overlaps it most; a word in a gap goes to the nearest turn."""
    best = overlap_speaker(a, b, turns)
    if best is None and turns:
        mid = (a + b) / 2
        best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
    return best


def _join(dst, src):
    dst["text"] += src["text"]
    dst["end"] = src["end"]
    dst["words"] += src["words"]


def label(rows, turns):
    """Speaker per segment, or per word when word timestamps exist (then rows are re-split into turns in place).
    Speakers are renamed S1, S2… by order of first appearance. -> number of speakers found."""
    order = {}
    if rows and all("words" in r for r in rows):
        new = []
        for r in rows:
            for a, b, w in r["words"]:
                spk = who(a, b, turns)
                if spk is not None:
                    order.setdefault(spk, f"S{len(order) + 1}")
                lab = order.get(spk)
                if new and new[-1].get("speaker") == lab and a - new[-1]["end"] < 1.5:
                    _join(new[-1], {"text": w, "end": b, "words": [(a, b, w)]})
                else:
                    new.append({"start": a, "end": b, "text": w, "speaker": lab, "words": [(a, b, w)]})
        # smoothing: a 1-2 word blip under 0.8 s between turns goes to the previous speaker
        merged = []
        for r in new:
            blip = len(r["words"]) <= 2 and r["end"] - r["start"] < 0.8
            same = merged and merged[-1].get("speaker") == r.get("speaker") and r["start"] - merged[-1]["end"] < 1.5
            if merged and (blip or same):
                _join(merged[-1], r)
            else:
                merged.append(r)
        for r in merged:
            r["text"] = r["text"].strip()
            if not r["speaker"]:
                r.pop("speaker")
        rows[:] = merged
        return len({r["speaker"] for r in rows if r.get("speaker")})
    for r in rows:
        best = overlap_speaker(r["start"], r["end"], turns)
        if best is not None:
            order.setdefault(best, f"S{len(order) + 1}")
            r["speaker"] = order[best]
    return len(order)
