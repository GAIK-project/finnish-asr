"""The public test sets: committed scores reproduce from the committed per-utterance files."""

import json

import pytest

import score_benchmark as sb

RESULTS = sb.RESULTS_DIR / "benchmarks"


@pytest.mark.parametrize("bench", ["fleurs_fi", "voxpopuli_fi", "skn_fi"])
def test_committed_scores_reproduce_from_the_jsonl(bench: str) -> None:
    """Every row with a committed per-utterance file reproduces from it. A row adopted without that file
    (scored and recounted elsewhere, outputs not published) must say so in its meta.json."""
    committed = json.loads((RESULTS / bench / "scores.json").read_text(encoding="utf-8"))["arms"]
    fresh = sb.score_rows(bench)
    have = {r["arm_id"] for r in fresh}
    assert fresh == [r for r in committed if r["arm_id"] in have]
    for row in (r for r in committed if r["arm_id"] not in have):
        meta = json.loads((RESULTS / bench / f"{row['arm_id']}.meta.json").read_text(encoding="utf-8"))
        assert meta["coverage_and_references_verified"] and meta["independent_WER_CER_recount_verified"]
        assert meta["evaluation_run"] and meta["utterances"] == row["utterances"]
        assert len(meta["output_sha256"]) == 64 and len(meta["input_manifest_sha256"]) == 64


@pytest.mark.parametrize("bench", ["fleurs_fi", "voxpopuli_fi", "skn_fi"])
def test_rescoring_keeps_the_adopted_rows(bench: str) -> None:
    """A rescore must not drop the rows whose per-utterance files are not in the repository."""
    committed = json.loads((RESULTS / bench / "scores.json").read_text(encoding="utf-8"))["arms"]
    assert {r["arm_id"] for r in committed} <= {r["arm_id"] for r in sb.all_rows(bench)}
    assert "vllm_nemotron-3.5-transcribe" in {r["arm_id"] for r in sb.all_rows(bench)}


def test_rescoring_a_local_set_keeps_the_arms_run_elsewhere() -> None:
    committed = json.loads((RESULTS / "lamurre_fi" / "scores.json").read_text(encoding="utf-8"))["arms"]
    here = [committed[0]]
    kept = sb.adopted_rows("lamurre_fi", here)
    assert {r["arm_id"] for r in here + kept} == {r["arm_id"] for r in committed}


def test_a_run_under_way_is_left_out(tmp_path, monkeypatch) -> None:
    d = tmp_path / "benchmarks" / "fleurs_fi"
    d.mkdir(parents=True)
    row = json.dumps({"id": "a.wav", "ref": "yksi kaksi", "hyp": "yksi kaksi", "seconds": 1.0}) + "\n"
    (d / "hf_whisper-large-v3.jsonl").write_text(row * 2, encoding="utf-8")
    (d / "half.jsonl").write_text(row, encoding="utf-8")
    monkeypatch.setattr(sb, "RESULTS_DIR", tmp_path)
    assert [r["arm_id"] for r in sb.score_rows("fleurs_fi")] == ["hf_whisper-large-v3"]


def test_lamurre_has_numbers_only_and_falls_back_to_its_scores_json() -> None:
    d = RESULTS / "lamurre_fi"
    if list(d.glob("*.jsonl")):
        pytest.skip("local LA-murre files present (gitignored); the fallback is not used")
    committed = json.loads((d / "scores.json").read_text(encoding="utf-8"))["arms"]
    assert sb.score("lamurre_fi", write=False) == committed
    assert committed and all(r["utterances"] == 583 for r in committed)
    labels = {r["arm_id"]: r["label"] for r in committed}
    assert all(labels[a] == sb.LABELS.get(a, a) for a in labels)  # as the scorer would write them
    for row in committed:  # numbers and identifiers, no text fields
        assert set(row) == {
            "arm_id", "label", "utterances", "WER", "CER", "SUB", "DEL", "INS",
            "ref_words", "empty_hyps", "seconds_per_utterance", "model", "gpu",
        }  # fmt: skip


def test_readme_benchmark_table_matches_the_scores() -> None:
    readme = (sb.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    table = readme[readme.index(sb.START) + len(sb.START) : readme.index(sb.END)]
    skn = {r["arm_id"]: r for r in sb.score_rows("skn_fi")}
    assert f"| Whisper large-v3 | {skn['hf_whisper-large-v3']['WER']:.1f} |" in table
    published = skn["ft_whisper-large-v3-fi-skn-punct-best"]["WER"]
    assert f"| **Ours: first model (v1.0)** | {published:.1f} |" in table
    variant = skn["ft_whisper-large-v3-fi-skn-punct-ts"]["WER"]
    assert f"| **Ours: timestamps version** | {variant:.1f} |" in table


def test_timestamp_variant_numbers_in_the_docs() -> None:
    """The variant's benchmark numbers that the README and the cards quote."""
    rows = {b: {r["arm_id"]: r for r in sb.score_rows(b)} for b in ("skn_fi", "fleurs_fi", "voxpopuli_fi")}
    ts, pub = "ft_whisper-large-v3-fi-skn-punct-ts", "ft_whisper-large-v3-fi-skn-punct-best"
    assert [round(rows[b][ts]["WER"], 1) for b in rows] == [21.4, 7.4, 11.2]
    assert [round(rows[b][pub]["WER"], 1) for b in rows] == [21.1, 7.6, 10.8]
    assert round(rows["skn_fi"][ts]["CER"], 1) == 8.7


def test_transform_lowercases_and_drops_punctuation() -> None:
    assert sb.transform(False)("Hei, Maailma!\nToinen  rivi.") == [["hei", "maailma", "toinen", "rivi"]]
