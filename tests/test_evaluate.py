import pytest

from eval.evaluate import read_manifest, score


def test_score_perfect():
    s = score(["ሰላም ለዓለም"], ["ሰላም ለዓለም"])
    assert s == {"wer_raw": 0.0, "cer_raw": 0.0, "wer_norm": 0.0, "cer_norm": 0.0}


def test_normalization_forgives_homophones_and_punctuation():
    s = score(["ሰላም ለዓለም።"], ["ሰላም ለኣለም"])
    assert s["wer_raw"] == pytest.approx(0.5)  # 1 of 2 words differs
    assert s["wer_norm"] == 0.0


def test_read_manifest_skips_empty_refs(tmp_path):
    m = tmp_path / "manifest.tsv"
    m.write_text('path\treference\na.wav\tሰላም "ጥቅስ"\nb.wav\t \n', encoding="utf-8")
    clips = read_manifest(m)
    assert len(clips) == 1
    assert clips[0].path == tmp_path / "a.wav"
    assert clips[0].reference == 'ሰላም "ጥቅስ"'
