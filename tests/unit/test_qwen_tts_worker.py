"""tools/qwen-tts: splitting long texts into chunks and joining the chunks' audio (without torch)."""
import importlib.util

import numpy as np
import pytest

from gb10_assets.server.config import REPO_ROOT


@pytest.fixture(scope="module")
def run_py():
    spec = importlib.util.spec_from_file_location("qwen_tts_run", REPO_ROOT / "tools" / "qwen-tts" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_short_text_is_one_chunk(run_py):
    assert run_py.split_text("Hallo, schön dass du da bist.") == [("Hallo, schön dass du da bist.", True)]
    assert run_py.split_text(" \n\n ") == []


def test_sentences_paragraphs_and_line_breaks(run_py):
    text = "Erster Satz. Zweiter Satz!\nNoch im Absatz?\n\n\nNeuer Absatz. Ende."
    assert run_py.split_text(text, limit=30) == [
        ("Erster Satz. Zweiter Satz!", False), ("Noch im Absatz?", True), ("Neuer Absatz. Ende.", True)]


def test_chunks_respect_the_limit(run_py):
    sentence = "Das ist ein Satz mit einigen Wörtern, der sich wiederholt. "
    long = sentence * 40 + "Ein Satz ohne Ende " + "und weiter " * 60
    chunks = run_py.split_text(long, limit=200, first_limit=80)
    assert all(len(c) <= 200 for c, _ in chunks) and len(chunks[0][0]) <= 80
    assert " ".join(c for c, _ in chunks).split() == long.split()  # nothing lost, nothing doubled
    assert [e for _, e in chunks] == [False] * (len(chunks) - 1) + [True]
    assert chunks[0][0].endswith("wiederholt.")  # cut at a sentence end


def test_cjk_is_weighted_and_joined_without_spaces(run_py):
    chunks = run_py.split_text("你好。我很好！谢谢。" * 6, limit=40)
    assert all(run_py._weight(c) <= 40 for c, _ in chunks) and len(chunks) > 1
    assert "".join(c for c, _ in chunks) == "你好。我很好！谢谢。" * 6


def test_join_trims_edges_and_inserts_pauses(run_py):
    sr = 1000
    tone = np.r_[np.zeros(200), np.full(100, 0.5), np.zeros(300)].astype(np.float32)
    out = run_py.join([(tone, False), (tone, True), (tone, True)], sr)
    keep = int(run_py.KEEP_S * sr)
    voiced = 100 + 2 * keep
    pauses = int(run_py.SENTENCE_PAUSE_S * sr) + int(run_py.PARAGRAPH_PAUSE_S * sr)
    assert len(out) == 3 * voiced + pauses
