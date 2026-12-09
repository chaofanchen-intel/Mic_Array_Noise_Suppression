"""Dataset adapters on small synthetic fixtures (STARSS23, DNS 5, DiPCo, AMI): parsing, selection rules, geometry."""
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from mapoc.datasets import dipco, dns_challenge, starss23
from mapoc.manifest import read_manifest


@pytest.fixture
def starss23_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    raw = tmp_path / "raw" / "starss23"
    raw.mkdir(parents=True)
    audio = io.BytesIO()
    sf.write(audio, np.zeros((7200, 4)), 24000, format="WAV")
    with ZipFile(raw / "mic_eval.zip", "w") as archive:
        archive.writestr("mic_eval/mix001.wav", audio.getvalue())
    with ZipFile(raw / "metadata_eval.zip", "w") as archive:
        archive.writestr("metadata_eval/mix001.csv", "1,0,1,-180,0,130\n1,5,2,30,10,200\n3,5,2,30,10,200\n")
        archive.writestr("metadata_eval/mix002.csv", "")
    return raw


def test_starss23_multievent_truth(starss23_source, capsys):
    path = starss23.build(limit=1)
    assert path.name == "starss23_mic_eval_smoke1.jsonl"
    item, = read_manifest(path)
    assert item.item_id == "mix001"
    assert item.native_fs == item.runner_fs == 24000
    assert item.channel_ids == [1, 2, 3, 4]
    assert "mix002" in capsys.readouterr().out
    truth = json.loads(item.path(item.references["doa_truth"]).read_text())
    assert truth["frames"] == [[0, []], [2400, [[180, 0], [30, 10]]], [4800, []]]
    assert truth["events"] == [[2400, [[0, 1, 180, 0, 130], [5, 2, 30, 10, 200]]]]
    assert truth["out_of_audio_events"] == [[7200, [[5, 2, 30, 10, 200]]]]
    assert item.conditions["out_of_audio_event_count"] == 1


def test_starss23_rejects_unlabeled_audio(starss23_source):
    with ZipFile(starss23_source / "metadata_eval.zip", "w") as archive:
        archive.writestr("metadata_eval/mix002.csv", "")
    with pytest.raises(ValueError, match="labels missing=.*mix001"):
        starss23.build()


@pytest.mark.parametrize("track", ["headset", "speakerphone"])
def test_dns_dev_test_noisy_only(tmp_path, monkeypatch, track):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    raw = tmp_path / "raw" / "dns-challenge"
    raw.mkdir(parents=True)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(480), 48000, format="WAV")
    folder = f"V5_dev_testset/{dns_challenge.TRACKS[track]}"
    with ZipFile(raw / "V5_dev_testset.zip", "w") as archive:
        archive.writestr(f"{folder}/noisy/recording.wav", audio.getvalue())
        archive.writestr(f"{folder}/enrol/recording.wav", audio.getvalue())
        if track == "speakerphone":
            archive.writestr(f"{folder}/transcripts/{dns_challenge.SPEAKERPHONE_TSV}",
                             "0\trecording.wav\tTarget words.\n1\tother.wav\tDo not join.\n")
    item, = read_manifest(dns_challenge.build(track))
    assert item.item_id == f"{track}/recording"
    assert item.native_fs == item.runner_fs == 48000
    assert item.num_mics == 1 and item.license_class == "unknown"
    assert "/noisy/" in item.mic
    if track == "speakerphone":
        assert set(item.references) == {"transcript"}
        assert item.path(item.references["transcript"]).read_text() == "Target words.\n"
    else:
        assert item.references == {}


def test_dipco_preserves_channel_order_and_uses_separate_clocks(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    release = tmp_path / "extracted" / "dipco" / "Dipco"
    audio = release / "audio" / "eval"
    annotations = release / "transcriptions" / "eval"
    audio.mkdir(parents=True)
    annotations.mkdir(parents=True)
    samples = np.arange(640, dtype=np.int16)
    for channel in reversed(dipco.CHANNELS):
        sf.write(audio / f"S08_U03.CH{channel}.wav", samples + 1000 * channel, 16000)
    sf.write(audio / "S08_P25.wav", samples, 16000)
    row = {
        "session_id": "S08", "speaker_id": "P25", "words": "[noise] hello",
        "start_time": {"U03": "00:00:00.01", "close-talk": "00:00:00.02"},
        "end_time": {"U03": "00:00:00.03", "close-talk": "00:00:00.03"},
    }
    past_end = {**row, "end_time": {**row["end_time"], "U03": "00:00:00.05"}}
    (annotations / "S08.json").write_text(json.dumps([row, past_end]))
    path = dipco.build(device="U03", session="S08")
    item, = read_manifest(path)
    skipped, = json.loads(path.with_suffix(".skipped.json").read_text())
    assert skipped["item_id"] == "S08_U03_00001"
    assert skipped["array_samples"] == [160, 800] and skipped["array_frames"] == 640
    assert item.item_id == "S08_U03_00000"
    assert item.group == {"session": "S08", "speaker": "P25", "device": "U03"}
    assert item.sync == "sample_synchronous"
    assert set(item.references) == {"close_talk", "transcript"}
    mic, _ = sf.read(item.path(item.mic), dtype="int16")
    close, _ = sf.read(item.path(item.references["close_talk"]), dtype="int16")
    np.testing.assert_array_equal(mic, samples[160:480, None] + 1000 * np.arange(1, 8))
    np.testing.assert_array_equal(close, samples[320:480])
    assert item.path(item.references["transcript"]).read_text() == "[noise] hello\n"
    # protocol selection rule: utterances shorter than min_dur_s are left out (not an audit exclusion)
    path = dipco.build(device="U03", session="S08", min_dur_s=0.02)       # the 0.02 s utterance is kept
    assert path.name == "dipco_eval_u03_s08_min0.02s.jsonl" and len(list(read_manifest(path))) == 1
    with pytest.raises(ValueError, match="no DiPCo utterances"):
        dipco.build(device="U03", session="S08", min_dur_s=0.03)


def test_dipco_geometry_ring_plus_centre():
    xyz = np.asarray(dipco.MIC_XYZ)
    assert xyz.shape == (7, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz[:6], axis=1), 0.035, atol=1e-6)
    np.testing.assert_allclose(xyz[dipco.REF_MIC], 0.0)
    d = np.linalg.norm(xyz[:6] - np.roll(xyz[:6], -1, axis=0), axis=1)   # hexagon: side == radius
    np.testing.assert_allclose(d, 0.035, atol=1e-6)


def test_starss23_speech_only_truth(starss23_source, capsys):
    with ZipFile(starss23_source / "metadata_eval.zip", "w") as archive:
        # mix001: speech (class 1) at frame 1 together with a domestic sound (class 5); mix002: no speech at all
        archive.writestr("metadata_eval/mix001.csv", "1,1,1,-180,0,130\n1,5,2,30,10,200\n2,5,2,30,10,200\n")
        archive.writestr("metadata_eval/mix002.csv", "1,8,0,10,0,100\n")
    audio = io.BytesIO()
    sf.write(audio, np.zeros((7200, 4)), 24000, format="WAV")
    with ZipFile(starss23_source / "mic_eval.zip", "a") as archive:
        archive.writestr("mic_eval/mix002.wav", audio.getvalue())
    path = starss23.build(speech_only=True)
    assert path.name == "starss23_mic_eval_speech.jsonl"
    item, = read_manifest(path)
    assert item.item_id == "mix001" and item.conditions["eval_role"] == "speech_doa"
    assert "mix002" in capsys.readouterr().out
    truth = json.loads(item.path(item.references["doa_truth"]).read_text())
    assert truth["frames"] == [[0, []], [2400, [[180, 0]]], [4800, []]]
    assert truth["scored_classes"] == [0, 1]
    assert truth["other_events"] == [[2400, [[5, 2, 30, 10, 200]]], [4800, [[5, 2, 30, 10, 200]]]]


def _ami_annotations(path):
    seg = ('<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">'
           '<segment nite:id="m.sync.1" channel="2" transcriber_start="0.01" transcriber_end="0.04">'
           '<nite:child href="ES2008a.B.words.xml#id(ES2008a.B.words0)..id(ES2008a.B.words2)"/></segment>'
           '<segment nite:id="m.sync.2" channel="2" transcriber_start="0.05" transcriber_end="0.051">'
           '<nite:child href="ES2008a.B.words.xml#id(ES2008a.B.words3)"/></segment>'
           '<segment nite:id="m.sync.3" channel="2" transcriber_start="0.06" transcriber_end="0.09">'
           '<nite:child href="ES2008a.B.words.xml#id(ES2008a.B.words4)"/></segment></nite:root>')
    words = ('<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">'
             '<w nite:id="ES2008a.B.words0">Good</w><w nite:id="ES2008a.B.words1" punc="true">,</w>'
             '<w nite:id="ES2008a.B.words2">morning</w><w nite:id="ES2008a.B.words3">hi</w>'
             '<vocalsound nite:id="ES2008a.B.words4" type="laugh"/></nite:root>')
    with ZipFile(path, "w") as z:
        z.writestr("segments/ES2008a.B.segments.xml", seg)
        z.writestr("words/ES2008a.B.words.xml", words)


def test_ami_segments_array_and_lapel(tmp_path, monkeypatch):
    from mapoc.datasets import ami
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    raw = tmp_path / "raw" / "ami"
    raw.mkdir(parents=True)
    samples = np.arange(1600, dtype=np.int16)
    for c in range(1, 9):
        sf.write(raw / f"ES2008a.Array1-{c:02d}.wav", samples + 100 * c, 16000, subtype="PCM_16")
    sf.write(raw / "ES2008a.Lapel-2.wav", -samples, 16000, subtype="PCM_16")
    _ami_annotations(raw / ami.ANNOTATIONS)
    items = list(read_manifest(ami.build()))
    # segment 3 holds only a vocal sound -> dropped; segment 2 kept without min_dur
    assert [it.conditions["segment_id"] for it in items] == ["m.sync.1", "m.sync.2"]
    it = items[0]
    assert it.num_mics == 8 and it.ref_mic == 0 and it.group == {"meeting": "ES2008a", "speaker": "B"}
    np.testing.assert_allclose(np.linalg.norm(np.asarray(it.mic_xyz_m), axis=1), 0.10, atol=1e-6)
    mic, _ = sf.read(it.path(it.mic), dtype="int16")
    np.testing.assert_array_equal(mic, samples[160:640, None] + 100 * np.arange(1, 9))
    lap, _ = sf.read(it.path(it.references["close_talk"]), dtype="int16")
    np.testing.assert_array_equal(lap, -samples[160:640])
    assert it.path(it.references["transcript"]).read_text() == "Good morning\n"
    short = list(read_manifest(ami.build(min_dur_s=0.02)))
    assert [it.conditions["segment_id"] for it in short] == ["m.sync.1"]