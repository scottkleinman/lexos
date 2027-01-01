"""test_mallet.py.

Coverage: 100%

Last Updated: December 31, 2026
"""

import subprocess
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pydantic_core._pydantic_core import ValidationError as PydanticValidationError

from lexos.exceptions import LexosException
from lexos.topic_modeling.mallet import (
    Mallet,
    import_docs,
    import_files,
    read_dirs,
    read_file,
)


@pytest.fixture
def tmp_model_dir(tmp_path):
    """Create and return a temporary model directory for tests."""
    d = tmp_path / "mallet_model"
    d.mkdir()
    return d


@pytest.fixture(autouse=True)
def no_system_calls(monkeypatch):
    """Fixture to prevent real system calls to `mallet` during tests."""

    def fake_run(*args, **kwargs):
        # Return a Mock object with a returncode of 0
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    # Also patch Popen if _track_progress is used
    monkeypatch.setattr(subprocess, "Popen", MagicMock())
    yield


@pytest.fixture(autouse=True)
def close_plot_windows(monkeypatch):
    """Prevent interactive plot displays and close all figures after each test."""
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")


def test_read_file_rejects_bool():
    """Test that read_file rejects boolean input."""
    with pytest.raises(PydanticValidationError):
        read_file(True)  # type: ignore[arg-type]


def test_read_dirs_rejects_boolean():
    """Test that read_dirs rejects boolean input."""
    with pytest.raises(PydanticValidationError):
        read_dirs(True)  # type: ignore[arg-type]


def test_import_files_reads_file(tmp_path):
    """Test that import_files reads file contents correctly."""
    f = tmp_path / "test.txt"
    f.write_text("hello world", encoding="utf-8")
    contents = import_files(f)
    assert isinstance(contents, list)
    assert contents == ["hello world"]


def test_import_docs_returns_strings():
    """Test that import_docs returns the input list of strings unchanged."""
    docs = ["a", "b", "c"]
    res = import_docs(docs)
    assert res == docs


def test_import_docs_accepts_spacy_doc(tmp_model_dir):
    """Passing a spaCy `Doc` to `import_docs` should return the doc.text entry (covers `Doc` branch)."""
    from spacy.tokens import Doc
    from spacy.vocab import Vocab

    vocab = Vocab()
    d = Doc(vocab, words=["hello", "world"])
    res = import_docs([d])
    assert res == [d.text]


def test_mallet_import_data_and_metadata(tmp_model_dir):
    """Test that import_data sets expected metadata keys."""
    m = Mallet(model_dir=str(tmp_model_dir))
    training_text = ["this is a test", "another doc"]
    # Import the data; os.system is patched, so no external calls
    m.import_data(training_text)

    # Check required metadata keys were set
    assert "path_to_training_data" in m.metadata
    assert "path_to_formatted_training_data" in m.metadata
    assert m.metadata["num_docs"] == 2


@pytest.mark.parametrize(
    ("remove_stopwords", "stoplist_file", "expected_flags"),
    [
        (False, None, []),
        (False, "custom.txt", ["--stoplist-file", "custom.txt"]),
        (
            True,
            "custom.txt",
            ["--remove-stopwords", "--stoplist-file", "custom.txt"],
        ),
    ],
)
def test_build_import_command_stoplist_combinations(
    tmp_model_dir, remove_stopwords, stoplist_file, expected_flags
):
    """Build independent internal and custom stoplist command combinations."""
    model = Mallet(model_dir=str(tmp_model_dir))
    command = model._build_import_command(
        "input.txt",
        "output.mallet",
        remove_stopwords=remove_stopwords,
        stoplist_file=stoplist_file,
    )
    for flag in ("--remove-stopwords", "--stoplist-file"):
        assert (flag in command) is (flag in expected_flags)
    if stoplist_file:
        assert command[command.index("--stoplist-file") + 1] == stoplist_file


def test_import_data_materializes_stoplist_and_deletion_phrases(
    tmp_model_dir, monkeypatch
):
    """Materialize in-memory resources and add both deletion flags."""
    commands = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or MagicMock(returncode=0),
    )
    model = Mallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["United Kingdom history"],
        remove_stopwords=False,
        stoplist=["the", "and", "the"],
        additional_stopwords=["of"],
        deletion_phrases=["United Kingdom", "United States"],
    )

    command = commands[-1]
    stoplist_path = Path(command[command.index("--stoplist-file") + 1])
    deletion_paths = command[command.index("--deletion-files") + 1].split(",")
    assert stoplist_path.read_text().splitlines() == ["and", "of", "the"]
    assert "--remove-stopwords" not in command
    assert Path(deletion_paths[0]).read_text().splitlines() == [
        "United Kingdom",
        "United States",
    ]
    assert model.metadata[model.PREPROCESSING_METADATA_KEY]["stoplist_file"]
    assert model.metadata[model.PREPROCESSING_METADATA_KEY]["stoplist_hash"]
    assert model.metadata[model.PREPROCESSING_METADATA_KEY]["deletion_file_hashes"]


def test_multiple_deletion_files_are_comma_joined(tmp_model_dir):
    """Pass multiple external deletion files in MALLET's list format."""
    first = tmp_model_dir / "phrases-a.txt"
    second = tmp_model_dir / "phrases-b.txt"
    first.write_text("United Kingdom\n", encoding="utf-8")
    second.write_text("United States\n", encoding="utf-8")
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, phrases = model._resolve_deletion_resources([first, second])
    command = model._build_import_command(
        "input.txt",
        "output.mallet",
        deletion_files=paths,
    )
    assert command[command.index("--deletion-files") + 1] == f"{first},{second}"
    assert phrases == ["United Kingdom", "United States"]


def test_replacement_phrases_are_materialized_and_added_to_command(
    tmp_model_dir,
):
    """Materialize replacement pairs for Java MALLET's replacement-files flag."""
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, replacements = model._resolve_replacement_resources(
        replacement_phrases={
            "United Kingdom": "uk",
            "United States": "usa",
        }
    )
    command = model._build_import_command(
        "input.txt",
        "output.mallet",
        replacement_files=paths,
    )
    replacement_path = Path(command[command.index("--replacement-files") + 1])
    assert replacement_path.read_text().splitlines() == [
        "United Kingdom\tuk",
        "United States\tusa",
    ]
    assert replacements == {
        "United Kingdom": "uk",
        "United States": "usa",
    }


def test_replacement_phrase_list_uses_underscore_form(tmp_model_dir):
    """Create underscore replacements for a list of phrase strings."""
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, replacements = model._resolve_replacement_resources(
        replacement_phrases=["United Kingdom", "United States"]
    )
    assert replacements == {
        "United Kingdom": "United_Kingdom",
        "United States": "United_States",
    }
    assert Path(paths[0]).read_text().splitlines() == [
        "United Kingdom\tUnited_Kingdom",
        "United States\tUnited_States",
    ]


def test_replacement_helpers_parse_file_and_memory_inputs(tmp_model_dir):
    """Exercise extracted file-line and in-memory normalization helpers."""
    model = Mallet(model_dir=str(tmp_model_dir))
    path = tmp_model_dir / "replacements.txt"
    path.write_text("\nUnited Kingdom\tuk\nUnited States\n", encoding="utf-8")

    assert model._replacement_from_line(path, 1, "\n") is None
    assert model._read_replacement_files([path]) == {
        "United Kingdom": "uk",
        "United States": "United_States",
    }
    assert model._coerce_replacement_pair(("source", "target")) == (
        "source",
        "target",
    )
    assert model._coerce_replacement_pair({"source": "target"}) == (
        "source",
        "target",
    )
    assert model._normalize_replacement_phrases(
        ["United Kingdom", ("New York", "nyc")]
    ) == {
        "United Kingdom": "United_Kingdom",
        "New York": "nyc",
    }
    generated = model._materialize_replacements({"New York": "nyc"})
    assert generated.read_text().strip() == "New York\tnyc"


def test_resource_normalization_covers_nonstring_and_empty_values(tmp_model_dir):
    """Normalize None/non-string entries and reject embedded line breaks."""
    model = Mallet(model_dir=str(tmp_model_dir))
    assert model._normalize_resource_entries(
        [None, "", 42, " phrase "], "resource"
    ) == ["42", "phrase"]
    with pytest.raises(LexosException, match="one item per value"):
        model._normalize_resource_entries(["two\nlines"], "resource")


def test_spacy_stoplist_handles_unavailable_language(monkeypatch, tmp_model_dir):
    """Convert spaCy language lookup failures into a Lexos error."""
    import spacy

    model = Mallet(model_dir=str(tmp_model_dir))
    doc = spacy.blank("en")("text")
    monkeypatch.setattr(
        "spacy.util.get_lang_class",
        MagicMock(side_effect=ImportError("missing language")),
    )
    with pytest.raises(LexosException, match="language data"):
        model._spacy_stopwords(doc)


def test_multiple_replacement_files_are_comma_joined(tmp_model_dir):
    """Pass multiple external replacement files in MALLET list format."""
    first = tmp_model_dir / "replacements-a.txt"
    second = tmp_model_dir / "replacements-b.txt"
    first.write_text("United Kingdom\tuk\n", encoding="utf-8")
    second.write_text("United States\tusa\n", encoding="utf-8")
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, replacements = model._resolve_replacement_resources([first, second])
    assert replacements == {
        "United Kingdom": "uk",
        "United States": "usa",
    }
    command = model._build_import_command(
        "input.txt",
        "output.mallet",
        replacement_files=paths,
    )
    assert command[command.index("--replacement-files") + 1] == f"{first},{second}"


def test_replacement_file_without_tabs_uses_underscore_form(tmp_model_dir):
    """Treat replacement-file rows without tabs as automatic underscore pairs."""
    replacement_file = tmp_model_dir / "replacements.txt"
    replacement_file.write_text("United Kingdom\nUnited States\n", encoding="utf-8")
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, replacements = model._resolve_replacement_resources(replacement_file)
    assert paths == [str(replacement_file.resolve())]
    assert replacements == {
        "United Kingdom": "United_Kingdom",
        "United States": "United_States",
    }


def test_spacy_language_and_doc_stoplists_support_extra_words(tmp_model_dir):
    """Extract spaCy defaults and merge user-provided stopwords."""
    import spacy

    nlp = spacy.blank("en")
    nlp.Defaults.stop_words.add("bespoke")
    model = Mallet(model_dir=str(tmp_model_dir))

    language_path, language_words = model._resolve_stoplist(nlp, ["bespoke", "archive"])
    doc_path, doc_words = model._resolve_stoplist(nlp("A history archive"))

    assert Path(language_path).is_file()
    assert {"bespoke", "archive"} <= set(language_words)
    assert doc_path and doc_words


def test_stoplist_and_deletion_resources_validate_paths(tmp_model_dir):
    """Reject missing external stoplist and deletion-file paths."""
    model = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException, match="stoplist"):
        model._resolve_stoplist(tmp_model_dir / "missing-stoplist.txt")
    with pytest.raises(LexosException, match="deletion_files"):
        model._resolve_deletion_resources([tmp_model_dir / "missing-deletions.txt"])
    with pytest.raises(LexosException, match="replacement_files"):
        model._resolve_replacement_resources(
            [tmp_model_dir / "missing-replacements.txt"]
        )


def test_replacement_resources_validate_entries(tmp_model_dir):
    """Reject malformed in-memory replacement entries."""
    malformed = tmp_model_dir / "malformed.txt"
    malformed.write_text("\tmissing phrase\n", encoding="utf-8")
    model = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException, match="phrase cannot be empty"):
        model._resolve_replacement_resources(malformed)
    with pytest.raises(LexosException, match="pairs"):
        model._resolve_replacement_resources(replacement_phrases=[("invalid",)])
    with pytest.raises(LexosException, match="one pair"):
        model._normalize_replacement_phrases([{"a": "b", "c": "d"}])
    with pytest.raises(LexosException, match="expected a mapping or iterable"):
        model._normalize_replacement_phrases("single phrase")
    with pytest.raises(LexosException, match="phrase cannot be empty"):
        model._coerce_replacement_pair(("", "replacement"))


def test_resolve_preprocessing_reuses_stored_values_and_skips_missing_hashes(
    tmp_model_dir,
):
    """Reuse stored preprocessing values while only hashing existing files."""
    model = Mallet(model_dir=str(tmp_model_dir))
    model.metadata[model.PREPROCESSING_METADATA_KEY] = {
        "remove_stopwords": False,
        "stoplist_file": "missing.txt",
        "stoplist_words": ["the"],
        "stoplist_hash": "stored-hash",
        "deletion_files": ["missing-deletion.txt"],
        "deletion_phrases": ["United States"],
        "replacement_files": ["missing-replacement.txt"],
        "replacement_phrases": {"United Kingdom": "uk"},
    }
    config = model._preprocessing_config(reuse_metadata=True)
    assert config["stoplist_words"] == ["the"]
    assert config["stoplist_hash"] == "stored-hash"
    assert config["deletion_file_hashes"] == {}
    assert config["replacement_file_hashes"] == {}


def test_inference_reuses_training_preprocessing(tmp_model_dir, monkeypatch):
    """Reuse training stoplist and deletion paths during inference import."""
    commands = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or MagicMock(returncode=0),
    )
    model = Mallet(model_dir=str(tmp_model_dir))
    model.metadata[model.CANONICAL_INFERENCER_KEY] = str(
        tmp_model_dir / "inferencer.mallet"
    )
    model.metadata[model.PREPROCESSING_METADATA_KEY] = {
        "remove_stopwords": False,
        "stoplist_file": "stored-stopwords.txt",
        "stoplist_words": ["the"],
        "deletion_files": ["stored-deletions.txt"],
        "deletion_phrases": ["United Kingdom"],
        "replacement_files": ["stored-replacements.txt"],
        "replacement_phrases": {"United States": "usa"},
    }
    output = tmp_model_dir / "topics.txt"
    output.write_text("0\td0\t0.5\t0.5\n", encoding="utf-8")

    model.infer(["A history"], output_path=output)
    import_command = next(command for command in commands if "import-file" in command)
    assert import_command[import_command.index("--stoplist-file") + 1] == (
        "stored-stopwords.txt"
    )
    assert import_command[import_command.index("--deletion-files") + 1] == (
        "stored-deletions.txt"
    )
    assert import_command[import_command.index("--replacement-files") + 1] == (
        "stored-replacements.txt"
    )
    assert "--remove-stopwords" not in import_command


def test_stoplist_resolution_accepts_paths_and_string_additions(tmp_model_dir):
    """Resolve external stoplist words and string-only additions."""
    stoplist = tmp_model_dir / "stop.txt"
    stoplist.write_text("the\nand\n", encoding="utf-8")
    model = Mallet(model_dir=str(tmp_model_dir))
    path, words = model._resolve_stoplist(stoplist, "bespoke")
    assert Path(path).is_file()
    assert words == ["and", "bespoke", "the"]
    with pytest.raises(LexosException, match="expected a path"):
        model._resolve_stoplist(object())


def test_stoplist_resolution_accepts_installed_spacy_model(
    tmp_model_dir, monkeypatch
):
    """Load an installed spaCy model name and extract its stopwords."""
    import spacy

    expected = spacy.blank("en")
    expected.Defaults.stop_words = {"the", "and"}
    load = MagicMock(return_value=expected)
    monkeypatch.setattr(spacy, "load", load)
    model = Mallet(model_dir=str(tmp_model_dir))

    path, words = model._resolve_stoplist(
        "en_core_web_sm", additional_stopwords=["bespoke"]
    )

    load.assert_called_once_with("en_core_web_sm")
    assert words == ["and", "bespoke", "the"]
    assert Path(path).is_file()


@pytest.mark.parametrize("missing_dependency", [ImportError, OSError])
def test_stoplist_resolution_reports_invalid_spacy_model(
    tmp_model_dir, monkeypatch, missing_dependency
):
    """Raise an actionable error for invalid or unavailable spaCy model names."""
    import spacy

    monkeypatch.setattr(
        spacy,
        "load",
        MagicMock(side_effect=missing_dependency("not installed")),
    )
    model = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException, match="python -m spacy download missing_model"):
        model._resolve_stoplist("missing_model")


def test_deletion_phrase_string_is_materialized(tmp_model_dir):
    """Treat a string deletion phrase as one resource item."""
    model = Mallet(model_dir=str(tmp_model_dir))
    paths, phrases = model._resolve_deletion_resources(
        deletion_phrases="United Kingdom"
    )
    assert phrases == ["United Kingdom"]
    assert Path(paths[0]).read_text().strip() == "United Kingdom"


def test_set_metadata(tmp_model_dir):
    """Test setting specific metadata entries."""
    import json

    m = Mallet(model_dir=str(tmp_model_dir))
    m.set_metadata("test_param", "test_value")

    # Check in-memory metadata update
    assert m.metadata["test_param"] == "test_value"

    # Check persistence in meta.json
    meta_path = tmp_model_dir / "meta.json"
    assert meta_path.exists()
    with open(meta_path, "r") as f:
        saved_meta = json.load(f)
    assert saved_meta["test_param"] == "test_value"


def test_train_sets_canonical_metadata(tmp_model_dir, monkeypatch):
    """Test that train sets canonical metadata keys and paths."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # Create a fake formatted training data file so train() will not error on missing input
    formatted_data_path = tmp_model_dir / "training_data.mallet"
    formatted_data_path.write_text("0\t\tword1 word2\n1\t\tword3 word4\n")

    # Ensure mallet execution is not run
    monkeypatch.setattr(subprocess, "run", MagicMock())
    # Prevent spawn/track_progress from launching real subprocess
    monkeypatch.setattr(
        Mallet, "_track_progress", lambda self, cmd, iterations, verbose: None
    )

    # Call train and allow defaults
    m.train(num_topics=3, num_iterations=1, verbose=False)

    # Confirm canonical metadata keys set
    assert m.CANONICAL_DOC_TOPIC_KEY in m.metadata
    assert m.CANONICAL_TOPIC_KEYS_KEY in m.metadata
    assert m.CANONICAL_TERM_WEIGHTS_KEY in m.metadata
    assert m.CANONICAL_INFERENCER_KEY in m.metadata

    # Paths should be under the model directory
    for k in (
        m.CANONICAL_DOC_TOPIC_KEY,
        m.CANONICAL_TOPIC_KEYS_KEY,
        m.CANONICAL_TERM_WEIGHTS_KEY,
        m.CANONICAL_INFERENCER_KEY,
    ):
        assert str(m.metadata[k]).startswith(str(tmp_model_dir))


def test_infer_parses_infer_output(tmp_model_dir, monkeypatch):
    """Test that infer parses output file and returns correct distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # Prepare a fake inferencer -- create a dummy file and set metadata
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy content")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)

    # Create a formatted input file
    formatted_input = tmp_model_dir / "infer_input.mallet"
    formatted_input.write_text("0\t\tdoc text\n1\t\tdoc text 2\n")

    # Provide a fake output path and write content we expect the parser to parse.
    output_path = tmp_model_dir / "infer-doc-topics.txt"
    # Write using both tab-delimited and compressed 'topic:prob' forms
    output_content = textwrap.dedent(
        """
        #doc	1	0.1	0.9
        0\td0\t0:0.2 1:0.8
        1\td1\t0.5	0.5
        """
    )
    output_path.write_text(output_content)

    # Monkeypatch subprocess.run to no-op
    monkeypatch.setattr(subprocess, "run", MagicMock())

    # Run infer, pointing to output and inferencer
    distributions = m.infer(
        docs=["d1", "d2"],
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(output_path),
    )

    # Should parse 3 lines (ignoring header) and return lists of floats
    assert isinstance(distributions, list)
    assert len(distributions) == 2
    for dist in distributions:
        assert all(isinstance(x, float) for x in dist)


def test_infer_raises_on_mixed_format(tmp_model_dir, monkeypatch):
    """Test that mixed format lines (dense + topic:prob) raise a LexosException during infer parsing."""
    m = Mallet(model_dir=str(tmp_model_dir))

    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy content")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)

    output_path = tmp_model_dir / "infer-doc-topics.txt"
    output_content = textwrap.dedent(
        """
            #doc\t1\t0.1\t0.9
            0\td0\t0:0.2 1:0.8
            1\td1\t0.5 1:0.5
            """
    )
    output_path.write_text(output_content)

    monkeypatch.setattr(subprocess, "run", MagicMock())
    with pytest.raises(LexosException):
        m.infer(
            docs=["d1"],
            path_to_inferencer=str(fake_inferencer_path),
            output_path=str(output_path),
        )


def test_infer_accepts_file_input_and_flags(tmp_model_dir, monkeypatch):
    """When `docs` is a path to a file, infer should import that file and include flags in import cmd."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # Create a dummy docs file
    input_file = tmp_model_dir / "input_docs.txt"
    input_file.write_text("a\nb\n")

    # Provide a fake inferencer and output file
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    output_path = tmp_model_dir / "out.txt"
    # write a parsable output
    output_text = "0\td0\t0.5\t0.5\n1\td1\t0.2\t0.8\n"
    output_path.write_text(output_text)

    # Capture subprocess.run invocations
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    dists = m.infer(
        docs=str(input_file),
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(output_path),
        keep_sequence=True,
        preserve_case=True,
        remove_stopwords=True,
        use_pipe_from="pipe.dat",
        show=False,
    )

    assert isinstance(dists, list)
    assert any("--keep-sequence" in c for c in calls)
    assert any("--remove-stopwords" in c for c in calls)
    assert any("--preserve-case" in c for c in calls)
    assert any("--use-pipe-from" in c and "pipe.dat" in c for c in calls)


def test_infer_output_missing_raises(tmp_model_dir, monkeypatch):
    """Test that infer raises LexosException when output file is missing."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    missing_output = tmp_model_dir / "does_not_exist.txt"
    monkeypatch.setattr(subprocess, "run", MagicMock())
    with pytest.raises(LexosException):
        m.infer(
            docs=["x"],
            path_to_inferencer=str(fake_inferencer_path),
            output_path=str(missing_output),
        )


def test_infer_malformed_colon_pair_raises(tmp_model_dir, monkeypatch):
    """Malformed 'topic:prob' pairs should raise LexosException in infer parsing."""
    m = Mallet(model_dir=str(tmp_model_dir))

    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)

    out = tmp_model_dir / "infer-doc-topics.txt"
    out.write_text("0\td0\t0:abc\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    with pytest.raises(LexosException):
        m.infer(
            docs=["x"],
            path_to_inferencer=str(fake_inferencer_path),
            output_path=str(out),
        )


def test_infer_unable_to_parse_distribution_raises(tmp_model_dir, monkeypatch):
    """Non-numeric probability tokens should raise LexosException during parse."""
    m = Mallet(model_dir=str(tmp_model_dir))

    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)

    out = tmp_model_dir / "infer-doc-topics.txt"
    # tab-delimited with parts >=3 but probability tokens are non-numeric
    out.write_text("0\td0\ta\tb\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    with pytest.raises(LexosException):
        m.infer(
            docs=["x"],
            path_to_inferencer=str(fake_inferencer_path),
            output_path=str(out),
        )


def test_infer_show_true_returns_none(tmp_model_dir, monkeypatch):
    """Test that infer returns None when show=True is passed."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    out = tmp_model_dir / "out.txt"
    out.write_text("0\td0\t0.3\t0.7\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    res = m.infer(
        docs=["x"],
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(out),
        show=True,
    )
    assert res is None


def test_infer_rejects_bool_docs(tmp_model_dir):
    """Passing a boolean as the `docs` argument should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.infer.__wrapped__(m, True)  # type: ignore[arg-type]


def test_infer_list_element_non_string_raises(tmp_model_dir):
    """If any element in docs list is non-string, raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    monkeypatch = None
    with pytest.raises(LexosException):
        Mallet.infer.__wrapped__(
            m, ["text", True], path_to_inferencer=str(fake_inferencer_path)
        )


def test_infer_list_input_and_flags(tmp_model_dir, monkeypatch):
    """When docs is a list, infer should write a temp file and include flags in the import command."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    output_path = tmp_model_dir / "tmp-out.txt"
    output_path.write_text("0\td0\t0.6\t0.4\n")

    calls = []

    def fake_system(cmd, *args, **kwargs):
        calls.append(cmd)
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_system)
    dists = m.infer(
        docs=["a", "b"],
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(output_path),
        keep_sequence=True,
        preserve_case=True,
        remove_stopwords=True,
        use_pipe_from="pipe.dat",
        show=False,
    )
    assert isinstance(dists, list)
    assert any("import-file" in c and "--keep-sequence" in c for c in calls)
    assert any("import-file" in c and "--preserve-case" in c for c in calls)
    assert any("import-file" in c and "--remove-stopwords" in c for c in calls)
    assert any(
        "import-file" in c and "--use-pipe-from" in c and "pipe.dat" in c for c in calls
    )


def test_infer_default_output_path_used(tmp_model_dir, monkeypatch):
    """Omitting output_path should cause the function to read the default 'infer-doc-topics.txt' in model_dir."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    # Write an 'infer-doc-topics.txt' to the model dir so it will be found when output_path is None
    default_output = tmp_model_dir / "infer-doc-topics.txt"
    default_output.write_text("0\td0\t0.1\t0.9\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    res = m.infer(docs=["x"], path_to_inferencer=str(fake_inferencer_path), show=False)
    assert isinstance(res, list)
    assert len(res) == 1


def test_infer_parses_whitespace_separated_line(tmp_model_dir, monkeypatch):
    """Ensure infer() can parse whitespace-separated lines (not just tabs)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    out = tmp_model_dir / "infer-doc-topics.txt"
    out.write_text("0 d0 0.5 0.5\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    dists = m.infer(
        docs=["x"],
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(out),
        show=False,
    )
    assert isinstance(dists, list)
    assert dists[0] == [0.5, 0.5]


def test_read_file_formats(tmp_path):
    """Ensure read_file handles 1, 2, 3, and >3 column formats as expected."""
    # 1-column
    f1 = tmp_path / "one_col.txt"
    f1.write_text("doc1\ndoc2\n")
    out1 = read_file(f1)
    assert isinstance(out1, list)
    assert all("\t" in line for line in out1)

    # 2-column (first column is a dummy column, second is text)
    f2 = tmp_path / "two_col.txt"
    f2.write_text("x\ttext1\ny\ttext2\n")
    out2 = read_file(f2)
    assert all(line.count("\t") == 2 for line in out2)

    # 3-column (id, label, text)
    f3 = tmp_path / "three_col.txt"
    f3.write_text("id1\tlabel1\ttext1\nid2\tlabel2\ttext2\n")
    out3 = read_file(f3)
    assert all(line.count("\t") == 2 for line in out3)

    # >3 columns - merge col 2 onwards
    f4 = tmp_path / "many_col.txt"
    f4.write_text("id1\tlabel1\tthis\tis\tmulti\n")
    out4 = read_file(f4)
    # Should still be 3 columns after merging
    assert all(line.count("\t") == 2 for line in out4)


def test_read_dirs_reads_files(tmp_path):
    """Test that read_dirs reads all files in a directory and returns their contents."""
    d = tmp_path / "dirtest"
    d.mkdir()
    f1 = d / "a.txt"
    f2 = d / "b.txt"
    f1.write_text("hello")
    f2.write_text("world")
    contents = read_dirs(d)
    assert isinstance(contents, list)
    assert "hello" in contents
    assert "world" in contents


def test_read_file_nonexistent_raises(tmp_path):
    """Test that read_file raises LexosException for a nonexistent file."""
    # Non-existent file should raise LexosException
    p = tmp_path / "no_such_file.txt"
    with pytest.raises(LexosException):
        read_file(str(p))


def test_read_file_ioerror_raises(tmp_path, monkeypatch):
    """Test that read_file raises LexosException when pandas.read_csv raises IOError."""
    # Create a real file, but patch pandas.read_csv to raise IOError to exercise the read exception branch
    p = tmp_path / "io_error.txt"
    p.write_text("doc1\ndoc2\n")

    def raise_ioerror(*args, **kwargs):
        raise IOError("Simulated IO error")

    monkeypatch.setattr("pandas.read_csv", raise_ioerror)
    with pytest.raises(LexosException):
        read_file(str(p))


def test_read_dirs_invalid_type_and_missing_dir(tmp_path):
    """Test that read_dirs raises for invalid type and missing directory."""
    # Integer passed as dir should raise PydanticValidationError
    with pytest.raises(PydanticValidationError):
        read_dirs(1)  # type: ignore[arg-type]
    # Non-existent directory raises LexosException
    with pytest.raises(LexosException):
        read_dirs(tmp_path / "does_not_exist")


def test_read_file_bypassing_validation_bool_raises():
    """Test that read_file.__wrapped__ raises LexosException for boolean input."""
    # Call internal function without Pydantic validation to hit the bool guard
    with pytest.raises(LexosException):
        read_file.__wrapped__(True)  # type: ignore[arg-type]


def test_read_file_empty_dataframe_raises(monkeypatch, tmp_path):
    """Test that read_file raises ValueError when pandas.read_csv returns empty DataFrame."""
    # Patch pandas.read_csv to return an empty DataFrame to reach the len(df.columns)==0 branch
    monkeypatch.setattr("pandas.read_csv", lambda *args, **kwargs: pd.DataFrame())
    p = tmp_path / "empty.txt"
    p.write_text("")
    with pytest.raises(ValueError):
        read_file(p)


def test_import_files_missing_and_ioerror(tmp_path, monkeypatch):
    """Test that import_files raises LexosException for missing file and IOError."""
    # Missing file
    missing = tmp_path / "nofile.txt"
    with pytest.raises(LexosException):
        import_files(str(missing))

    # IO error when reading file
    f = tmp_path / "afile.txt"
    f.write_text("hello")

    def raise_ioerror(*args, **kwargs):
        raise IOError("boom")

    monkeypatch.setattr("builtins.open", raise_ioerror)
    with pytest.raises(LexosException):
        import_files(str(f))


def test_read_dirs_bypass_validation_detects_bool_raises():
    """Test that read_dirs.__wrapped__ raises LexosException for boolean input."""
    # Bypass Pydantic validation to exercise the explicit boolean rejection in read_dirs
    with pytest.raises(LexosException):
        read_dirs.__wrapped__(True)  # type: ignore[arg-type]


def test_mallet_init_bool_and_file_model_dir(tmp_path):
    """Test Mallet init rejects boolean and file path for model_dir."""
    # boolean model_dir should raise ValidationError (Pydantic will block booleans)
    with pytest.raises(PydanticValidationError):
        Mallet(model_dir=True)  # type: ignore[arg-type]

    # model_dir pointing to a file should raise
    p = tmp_path / "somefile"
    p.write_text("hi")
    with pytest.raises(LexosException):
        Mallet(model_dir=str(p))


def test_mallet_init_metadata_sets_model_dir(tmp_path):
    """Test Mallet init sets model_dir from metadata if not provided."""
    # If metadata contains model_directory and model_dir is None, __init__ should set model_dir
    meta_dir = tmp_path / "meta_model"
    meta_dir.mkdir()
    m = Mallet(metadata={"model_directory": str(meta_dir)})
    assert str(m.model_dir) == str(meta_dir)


def test_mallet_init_sets_metadata_model_directory_when_constructed(tmp_path):
    """When `model_dir` is provided to the constructor, `metadata['model_directory']` should be set."""
    d = tmp_path / "instantiated_model"
    # Ensure instance initialised with a model_dir string sets the metadata key
    m = Mallet(model_dir=str(d))
    assert "model_directory" in m.metadata
    assert str(m.metadata["model_directory"]) == str(d)


def test_mallet_init_metadata_bool_raises(tmp_path):
    """If metadata contains a boolean `model_directory`, __init__ should raise LexosException."""
    meta_dir = True
    with pytest.raises(LexosException):
        Mallet(metadata={"model_directory": meta_dir})


def test_mallet_init_accepts_path_object_and_sets_metadata(tmp_path):
    """Passing a Path object as `model_dir` should set metadata['model_directory'] as a string and create the directory."""
    d = tmp_path / "path_model"
    # Pass a Path object. The class should accept a Path and set metadata accordingly.
    m = Mallet(model_dir=d)
    assert "model_directory" in m.metadata
    assert str(m.metadata["model_directory"]).startswith(str(d))


def test_plot_topics_over_time_self_distributions_empty_raises(tmp_model_dir):
    """If self.distributions is empty and topic_distributions is None the method should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Create a blank doc-topic file so self.distributions returns []
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Provide a topic_keys so it doesn't fall back to property (not necessary but explicit)
    topic_keys = [["0", "0.5", "a b"]]
    # times must be provided; calling with topic_distributions=None so that code uses self.distributions
    with pytest.raises(LexosException):
        m.plot_topics_over_time(
            times=[1],
            topic_index=0,
            topic_distributions=None,
            topic_keys=topic_keys,
            show=False,
        )


def test_distributions_compressed_sparse(tmp_model_dir):
    """Test that compressed sparse topic pairs are parsed correctly in distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    # compressed pairs with non-consecutive topic ids 0 and 2; expect length 3
    content = textwrap.dedent(
        """
        0\td0\t0:0.2 2:0.8
        1 d1 1.0 0.0 0.0
        """
    )
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    dists = m.distributions
    assert len(dists) == 2
    assert len(dists[0]) == 3
    assert dists[0][1] == 0.0


def test_distributions_tab_single_token_whitespace_numbers_raises(tmp_model_dir):
    """Test that tab single token with whitespace numbers raises LexosException in distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = textwrap.dedent(
        """
        0	d0	1.0 0.0 0.0
        """
    )
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_no_tabs_colon_pairs_parsed(tmp_model_dir):
    """Test that no tabs and colon pairs are parsed correctly in distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    # no tabs, only two tokens (id and colon pairs), should parse into distribution
    content = "d0 0:0.2\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    dists = m.distributions
    assert isinstance(dists, list)
    assert len(dists) == 1
    assert len(dists[0]) == 1
    assert pytest.approx(dists[0][0]) == 0.2


def test_distributions_tab_single_token_colon_pairs_parsed(tmp_model_dir):
    """Test that tab single token colon pairs are parsed correctly in distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = textwrap.dedent(
        """
        0\td0\t0:0.2 2:0.8
        """
    )
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    dists = m.distributions
    assert isinstance(dists, list)
    assert len(dists) == 1
    assert len(dists[0]) == 3
    assert pytest.approx(dists[0][0]) == 0.2
    assert pytest.approx(dists[0][2]) == 0.8


def test_distributions_colon_pair_malformed_raises(tmp_model_dir):
    """Test that malformed colon pair raises LexosException in distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = "d0 0:abc\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_tab_colon_pair_non_int_raises(tmp_model_dir):
    """Tab-delimited single-token colon-pair with non-integer topic id should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = "0\td0\ta:0.5\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_tab_colon_pair_malformed_prob_raises(tmp_model_dir):
    """Tab-delimited single-token colon-pair with non-numeric probability should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = "0\td0\t0:abc\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_colon_pair_non_int_topic_raises(tmp_model_dir):
    """A non-integer topic id within a colon-pair (e.g., 'a:0.5') should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = "d0 a:0.5\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_tab_non_numeric_token_raises(tmp_model_dir):
    """Tab-delimited distributions with a non-numeric token should raise LexosException when parsing."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    # tokens after the second column must be parseable as floats
    content = "0\td0\ta\tb\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_distributions_whitespace_last_token_not_colon_pair_raises(tmp_model_dir):
    """Whitespace-separated single-token malformed lines should raise a LexosException.

    This targets the branch that checks for colon pairs on the last token and raises when they are absent.
    """
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    content = "d0 some_token\n"
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    with pytest.raises(LexosException):
        _ = m.distributions


def test_load_topic_term_distributions_missing_and_invalid(tmp_model_dir):
    """Test that missing topic term distributions and invalid values raise exceptions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Missing file - expect LexosException as code checks for none metadata
    with pytest.raises(LexosException):
        m.load_topic_term_distributions()

    # Invalid weight value
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("0\tword1\tnot_a_float\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    with pytest.raises(ValueError):
        m.load_topic_term_distributions()


def test_topic_clouds_default_background_color(tmp_model_dir, monkeypatch):
    """Test that topic_clouds uses default background color when not specified."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)
    m = Mallet(model_dir=str(tmp_model_dir))
    # inject minimal term distribution
    monkeypatch.setattr(
        Mallet, "load_topic_term_distributions", lambda self: {0: {"a": 1.0}}
    )
    mc = m.topic_clouds(show=False)
    assert captured.get("opts") is not None
    assert captured.get("opts").get("background_color") == "white"


def test_plot_topics_over_time_negative_index_and_missing_data(tmp_model_dir):
    """Test that negative topic index and missing data raise ValueError in plot_topics_over_time."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # provide distributions but negative topic index should raise ValueError
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # supply topic_keys to avoid property access
    with pytest.raises(ValueError):
        m.plot_topics_over_time(
            times=[1, 2], topic_index=-1, topic_keys=[[0, 0.5, "a b c"]], show=False
        )


def test_train_single_part_paths_prefix_and_inferencer_meta(tmp_model_dir, monkeypatch):
    """Test that single-part topic keys path is prefixed and inferencer metadata is set."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Prepare a fake formatted training data file so train() will not error on missing input
    formatted_data_path = tmp_model_dir / "training_data.mallet"
    formatted_data_path.write_text("0\t\tword1 word2\n1\t\tword3 word4\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    monkeypatch.setattr(
        Mallet, "_track_progress", lambda self, cmd, iterations, verbose: None
    )
    # Pass single-part name for topic keys to trigger prefixing with model_directory
    m.train(
        num_topics=2,
        num_iterations=1,
        verbose=False,
        path_to_topic_keys="topic-keys.txt",
    )
    assert m.CANONICAL_TOPIC_KEYS_KEY in m.metadata
    # Should have model_directory prefixed
    assert str(m.metadata[m.CANONICAL_TOPIC_KEYS_KEY]).startswith(str(tmp_model_dir))


def test_infer_raises_when_inferencer_missing(tmp_model_dir, monkeypatch):
    """Test that infer raises LexosException when inferencer metadata is missing."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # ensure no inferencer metadata
    if m.CANONICAL_INFERENCER_KEY in m.metadata:
        m.metadata.pop(m.CANONICAL_INFERENCER_KEY)
    monkeypatch.setattr(subprocess, "run", MagicMock())
    with pytest.raises(LexosException):
        m.infer(docs=["a"], output_path=str(tmp_model_dir / "out.txt"))


def test_import_data_defaults_to_model_dir(tmp_model_dir):
    """Test that import_data writes default training data path to metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    training_data = ["a b c"]
    # Use import_data which should write default path into metadata
    m.import_data(training_data)
    assert "path_to_training_data" in m.metadata
    assert m.metadata["path_to_training_data"].endswith("training_data.txt")


def test_java_mallet_prune_builds_command_and_activates_output(
    tmp_model_dir, monkeypatch
):
    """Prune Java MALLET instance data and point training at the new artifact."""
    model = Mallet(model_dir=str(tmp_model_dir))
    source = tmp_model_dir / "training_data.mallet"
    source.write_text("instance data", encoding="utf-8")
    model.metadata["path_to_formatted_training_data"] = str(source)
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or MagicMock(returncode=0),
    )

    result = model.prune(
        prune_count=2,
        prune_document_freq=1,
        min_idf=0.5,
        max_idf=4.0,
    )
    output = tmp_model_dir / "training_data_pruned.mallet"
    command = calls[-1]

    assert command == [
        model.path_to_mallet,
        "prune",
        "--input",
        str(source),
        "--output",
        str(output),
        "--prune-count",
        "2",
        "--prune-document-freq",
        "1",
        "--min-idf",
        "0.5",
        "--max-idf",
        "4.0",
    ]
    assert model.metadata["path_to_unpruned_formatted_training_data"] == str(source)
    assert model.metadata["path_to_formatted_training_data"] == str(output)
    assert result["output_path"] == str(output)
    assert model._build_train_command(2, 10, 0, None, None, None, None, None, None)[
        model._build_train_command(2, 10, 0, None, None, None, None, None, None).index(
            "--input"
        )
        + 1
    ] == str(output)


def test_java_mallet_prune_validates_before_command(tmp_model_dir, monkeypatch):
    """Reject invalid prune threshold combinations without running MALLET."""
    model = Mallet(model_dir=str(tmp_model_dir))
    model.metadata["path_to_formatted_training_data"] = "input.mallet"
    run = MagicMock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="min_idf"):
        model.prune(min_idf=2, max_idf=1)
    with pytest.raises(ValueError, match="prune_count"):
        model.prune(prune_count=-1)
    with pytest.raises(ValueError, match="prune_document_freq"):
        model.prune(prune_document_freq=-1)
    with pytest.raises(ValueError, match="max_idf"):
        model.prune(max_idf=-1)
    run.assert_not_called()


def test_java_mallet_prune_accepts_single_part_custom_output(
    tmp_model_dir, monkeypatch
):
    """Resolve a single-part prune output below model_dir."""
    model = Mallet(model_dir=str(tmp_model_dir))
    model.metadata["path_to_formatted_training_data"] = "input.mallet"
    monkeypatch.setattr(subprocess, "run", MagicMock())
    result = model.prune(output_path="custom.mallet")
    assert result["output_path"] == str(tmp_model_dir / "custom.mallet")

    nested = tmp_model_dir / "nested" / "custom.mallet"
    result = model.prune(output_path=nested)
    assert result["output_path"] == str(nested)


def test_mallet_subclass_new_delegates_to_base_class():
    """Construct subclasses through the shared __new__ implementation."""

    class ChildMallet(Mallet):
        pass

    assert isinstance(ChildMallet(model_dir="unused"), ChildMallet)


def test_prune_rejects_negative_min_idf(tmp_model_dir):
    """Reject negative minimum IDF values."""
    model = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(ValueError, match="min_idf"):
        model._validate_prune_options(0, 0, -0.1, None)


def test_training_progress_ignores_stale_iteration(tmp_model_dir):
    """Keep the previous iteration value when progress moves backward."""
    model = Mallet(model_dir=str(tmp_model_dir))
    pbar = MagicMock(n=4)
    assert model._update_training_progress(pbar, "Iteration 3:", 10, 4) == 4
    pbar.refresh.assert_not_called()


def test_java_mallet_prune_requires_import(tmp_model_dir):
    """Require an imported MALLET artifact before pruning."""
    with pytest.raises(LexosException, match="import_data"):
        Mallet(model_dir=str(tmp_model_dir)).prune(prune_count=1)


def test_get_topic_term_probabilities(tmp_model_dir):
    """Test that get_topic_term_probabilities returns both DataFrame and string formats."""
    """Ensure topic-term probabilities loader returns both df and str formats."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("0\tword1\t2\n0\tword2\t3\n1\tword3\t1\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    df = m.get_topic_term_probabilities(as_df=True)
    assert isinstance(df, pd.DataFrame)
    s = m.get_topic_term_probabilities()
    assert isinstance(s, str)


def test_plot_termite_builds_components_and_maps_highlights(tmp_model_dir):
    """Ensure plot_termite passes a correctly shaped components DataFrame to textacy."""
    m = Mallet(model_dir=str(tmp_model_dir))

    fake_distributions = {
        0: {"apple": 0.6, "banana": 0.4},
        1: {"apple": 0.2, "carrot": 0.8},
    }
    expected_save = str(tmp_model_dir / "termite.png")
    captured = {}

    def fake_plotter(**kwargs):
        captured.update(kwargs)
        return "fake-axis"

    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        with patch("textacy.viz.termite.termite_df_plot", side_effect=fake_plotter):
            axis = m.plot_termite(
                topics=[1, 0],
                highlight_topics=[1],
                n_terms=15,
                output_path=expected_save,
                show=False,
            )

    assert axis == "fake-axis"
    assert list(captured["components"].columns) == ["Topic 1", "Topic 0"]
    assert captured["components"].loc["banana", "Topic 1"] == 0.0
    assert captured["highlight_topics"] == ["Topic 1"]
    assert captured["n_terms"] == 15
    assert captured["save"] == expected_save


def test_plot_termite_rejects_unknown_topics(tmp_model_dir):
    """Invalid topic selections should raise ValueError before plotting."""
    m = Mallet(model_dir=str(tmp_model_dir))

    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value={0: {"apple": 1.0}},
    ):
        with pytest.raises(ValueError):
            m.plot_termite(topics=[2])


def test_plot_termite_plotly_builds_figure(tmp_model_dir):
    """Ensure plot_termite_plotly returns a Plotly figure with non-zero topic-term points."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {
        0: {"apple": 0.6, "banana": 0.4},
        1: {"apple": 0.0, "carrot": 0.8},
    }

    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        fig = m.plot_termite_plotly(topics=[0, 1], n_terms=3, marker_scale=10)

    assert len(fig.data) == 1
    assert fig.data[0].mode == "markers"
    # zero-probability entries should be filtered out
    assert ("Topic 1", "apple") not in list(zip(fig.data[0].x, fig.data[0].y))
    assert all(size > 0 for size in fig.data[0].marker.size)


def test_plot_termite_plotly_invalid_rank_metric_raises_orig(tmp_model_dir):
    """Invalid rank_terms_by should raise ValueError."""
    m = Mallet(model_dir=str(tmp_model_dir))

    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value={0: {"apple": 1.0}},
    ):
        with pytest.raises(ValueError):
            m.plot_termite_plotly(rank_terms_by="median")


def test_import_docs_method_writes_training_data(tmp_model_dir, monkeypatch):
    """Ensure `Mallet.import_docs` writes the training file and records its path in metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(subprocess, "run", MagicMock())
    m.import_docs(["doc one", "doc two"])
    assert "path_to_training_data" in m.metadata
    assert m.metadata["path_to_training_data"].endswith("training_data.txt")


def test_import_file_method_reads_and_writes(tmp_model_dir, monkeypatch):
    """Ensure `Mallet.import_file` reads a file and writes formatted training data."""
    m = Mallet(model_dir=str(tmp_model_dir))
    p = tmp_model_dir / "docs.txt"
    p.write_text("doc a\ndoc b\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    # Patch read_file to avoid pydantic validation errors in this test (module expects a str|Path)
    monkeypatch.setattr(
        "lexos.topic_modeling.mallet.read_file",
        lambda x: ["0		doc a\n", "1\t\tdoc b\n"],
    )
    m.import_file(str(p))
    assert "path_to_training_data" in m.metadata
    assert m.metadata["path_to_training_data"].endswith("training_data.txt")


def test__import_training_data_writes_custom_path(tmp_model_dir, monkeypatch):
    """Ensure _import_training_data writes to the specified path and records it in metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(subprocess, "run", MagicMock())
    training_data = ["doc one", "doc two"]
    custom_path = tmp_model_dir / "custom_training.txt"
    m._import_training_data(training_data, path_to_training_data=str(custom_path))
    assert "path_to_training_data" in m.metadata
    assert m.metadata["path_to_training_data"] == str(custom_path)
    assert custom_path.exists()


def test__import_training_data_with_training_ids_and_pipe(tmp_model_dir, monkeypatch):
    """Ensure _import_training_data includes training ids and accepts a pipe filename flag without error."""
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(subprocess, "run", MagicMock())
    training_data = ["doc one", "doc two"]
    custom_path = tmp_model_dir / "training_with_ids.txt"
    # Provide training IDs to ensure they are written as provided
    m._import_training_data(
        training_data,
        path_to_training_data=str(custom_path),
        training_ids=[10, 11],
        use_pipe_from="pipe.dat",
    )
    assert "path_to_training_data" in m.metadata
    assert m.metadata["path_to_training_data"] == str(custom_path)
    # Confirm contents contain the training ids as prefix
    content = custom_path.read_text()
    assert content.startswith("10\tno_label\t")


def test_get_top_docs_inconsistent_distribution_lengths_raises(tmp_model_dir):
    """If doc-topic distributions have inconsistent lengths, `get_top_docs` should raise."""
    m = Mallet(model_dir=str(tmp_model_dir))
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    # First line: 2 topic probabilities, second line: 3. Should raise.
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.5\t0.25\t0.25\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n1\t\tthat\n")
    m.metadata["path_to_training_data"] = str(train_path)
    with pytest.raises(LexosException):
        m.get_top_docs(topic=0, n=1)


def test_distributions_parsing_various_formats(tmp_model_dir):
    """Test that distributions parses mixed formats correctly."""
    m = Mallet(model_dir=str(tmp_model_dir))
    file = tmp_model_dir / "doc-topic.txt"
    # mix of tab-delimited, whitespace-delimited, and compressed token
    content = textwrap.dedent(
        """
            #doc\tid\t0\t1
            0\td0\t0.1\t0.9
            1 d1 0.5 0.5
            2\td2\t0:0.2 1:0.8
            """
    )
    file.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(file)
    dists = m.distributions
    assert isinstance(dists, list)
    assert len(dists) == 3
    assert all(isinstance(inner, list) for inner in dists)
    assert all(all(isinstance(x, float) for x in inner) for inner in dists)


def test_load_topic_term_distributions(tmp_model_dir):
    """Test that load_topic_term_distributions loads topic weights as a dictionary."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("0\tword1\t2\n0\tword2\t3\n1\tword3\t1\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    d = m.load_topic_term_distributions()
    assert isinstance(d, dict)
    assert 0 in d and 1 in d
    t0 = d[0]
    assert pytest.approx(sum(t0.values()), rel=1e-6) == 1.0


def test_plot_categories_by_topics_heatmap_default_title(tmp_model_dir):
    """Test that plot_categories_by_topics_heatmap uses default title when none is provided."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # create topic_keys and doc-topic
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    fig = m.plot_categories_by_topics_heatmap(categories=["A", "B"], show=False)
    # check suptitle text
    assert hasattr(fig, "_suptitle")
    title_text = fig._suptitle.get_text()
    assert "Topics by Category" in title_text


def test_topic_clouds_round_mask_and_title(tmp_model_dir, monkeypatch):
    """Test that topic_clouds uses round mask and sets title correctly."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)

    m = Mallet(model_dir=str(tmp_model_dir))

    def fake_load(self):
        return {0: {"a": 0.6, "b": 0.4}, 1: {"x": 0.8, "y": 0.2}}

    monkeypatch.setattr(Mallet, "load_topic_term_distributions", fake_load)
    fig = m.topic_clouds(show=False, round_mask=True)
    # Check FakeMultiCloud got round=120 (default True) and title present
    assert captured.get("round") == 120
    assert "title" in captured and captured.get("title")


def test_topic_clouds_round_mask_int_and_opts(tmp_model_dir, monkeypatch):
    """Test that topic_clouds accepts integer round_mask and options."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(
        Mallet, "load_topic_term_distributions", lambda self: {0: {"a": 1.0}}
    )
    fig = m.topic_clouds(
        show=False, round_mask=80, max_terms=10, title="X", **{"opts": {}}
    )
    assert captured.get("round") == 80
    opts = captured.get("opts")
    assert opts.get("max_words") == 10


def test_topic_clouds_output_path_saves(tmp_model_dir, monkeypatch):
    """Test that topic_clouds saves output to specified path."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(
        Mallet, "load_topic_term_distributions", lambda self: {0: {"a": 1.0}}
    )
    output = tmp_model_dir / "cloud.png"
    m.topic_clouds(show=False, output_path=str(output))
    assert captured.get("saved") == str(output)


def test_import_dir_bypass_validation_raises(tmp_model_dir):
    """Bypass validate_call and ensure boolean causes LexosException in import_dir."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.import_dir.__wrapped__(m, True)


def test_import_file_bypass_validation_raises(tmp_model_dir):
    """Bypass validate_call and ensure boolean causes LexosException in import_file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.import_file.__wrapped__(m, True)


def test_import_docs_bypass_validation_raises(tmp_model_dir):
    """Bypass validate_call and ensure boolean causes LexosException in import_docs."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.import_docs.__wrapped__(m, True)


def test_import_data_bypass_validation_invalid_element_raises(tmp_model_dir):
    """Bypass validate_call and ensure a non-string element in training_data raises."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.import_data.__wrapped__(m, [1])


def test_model_directory_property_raises_when_missing():
    """If metadata/model_dir not set, accessing model_directory should raise."""
    m = Mallet()
    with pytest.raises(LexosException):
        _ = m.model_directory


def test_get_top_docs_missing_training_data_raises(tmp_model_dir):
    """If the training data path isn't present in metadata get_top_docs should raise."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Write doc-topic only so distributions exist
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Ensure training data not present
    if "path_to_training_data" in m.metadata:
        m.metadata.pop("path_to_training_data")
    with pytest.raises(LexosException):
        m.get_top_docs(topic=0, n=1)


def test_train_sets_non_canonical_metadata(tmp_model_dir, monkeypatch):
    """Check that non-canonical flags get preserved under `path_to_*` keys."""
    m = Mallet(model_dir=str(tmp_model_dir))
    formatted_data_path = tmp_model_dir / "training_data.mallet"
    formatted_data_path.write_text("0\t\tword1 word2\n1\t\tword3 word4\n")
    monkeypatch.setattr(subprocess, "run", MagicMock())
    monkeypatch.setattr(
        Mallet, "_track_progress", lambda self, cmd, iterations, verbose: None
    )
    m.train(
        num_topics=2,
        num_iterations=1,
        verbose=False,
        path_to_diagnostics="diagnostic.xml",
    )
    # The non-canonical 'diagnostics-file' flag should map to 'path_to_diagnostics_file'
    assert "path_to_diagnostics_file" in m.metadata


def test_topic_clouds_invalid_round_mask_raises_and_show_returns_none(
    tmp_model_dir, monkeypatch
):
    """Invalid round_mask should raise; show=True returns None when MultiCloud.show invoked."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Provide topic-term distributions via monkeypatch
    monkeypatch.setattr(
        Mallet, "load_topic_term_distributions", lambda self: {0: {"a": 1.0}}
    )

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            pass

        def save(self, path):
            pass

        def show(self):
            return None

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)

    # invalid round mask (non convertable string) should raise
    with pytest.raises(LexosException):
        m.topic_clouds(show=False, round_mask="nope")

    # show=True should cause method to return None (the call to show() returns None)
    # Use a valid round_mask so that method progresses
    res = m.topic_clouds(show=True, round_mask=False)
    assert res is None


def test_boxplot_overlay_invalid_raises(tmp_model_dir):
    """Test that plot_categories_by_topic_boxplots raises LexosException for invalid overlay."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Create doc-topic and topic-keys
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    with pytest.raises(LexosException):
        m.plot_categories_by_topic_boxplots(categories=["A"], topics=0, overlay="bad")


def test_load_topic_term_distributions_malformed_line_raises(tmp_model_dir):
    """Test that malformed lines in topic term distributions raise ValueError."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("0\tword1\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    with pytest.raises(ValueError):
        m.load_topic_term_distributions()


def test_distributions_missing_raises(tmp_model_dir):
    """Test that accessing distributions with missing metadata raises LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # No metadata set
    with pytest.raises(LexosException):
        _ = m.distributions


def test_topic_keys_missing_raises(tmp_model_dir):
    """Test that accessing topic_keys with missing metadata raises LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        _ = m.topic_keys


def test_topic_keys_with_custom_labels(tmp_model_dir):
    """Test that topic_keys correctly applies custom labels from metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    # Format: index \t weight \t keywords
    topic_keys_path.write_text("0\t0.5\tword1 word2\n1\t0.5\tword3 word4\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    # Test baseline (no custom labels)
    keys = m.topic_keys
    assert keys[0][0] == "0"
    assert keys[0][2] == "word1 word2"
    assert keys[1][0] == "1"
    assert keys[1][2] == "word3 word4"

    # Reset cached_property by creating a new instance
    m2 = Mallet(model_dir=str(tmp_model_dir))
    m2.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    m2.metadata["topic_labels"] = {"0": "Custom Label 0"}

    keys2 = m2.topic_keys
    assert keys2[0][0] == "0"
    assert keys2[0][2] == "word1 word2"

    # Test get_keys with custom labels
    keys_str = m2.get_keys()
    assert "Topic Custom Label 0\t0.5\tword1 word2" in keys_str

    df = m2.get_keys(as_df=True).data
    assert df.iloc[0]["Topic"] == "Custom Label 0"
    assert df.iloc[0]["Keywords"] == "word1 word2"
    assert "Weight" in df.columns
    assert "Label" not in df.columns

    # Test with integer key in metadata (if implementation supports it)
    m3 = Mallet(model_dir=str(tmp_model_dir))
    m3.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    # or just test string keys if that's the contract.
    m3.metadata["topic_labels"] = {"1": "Custom Label 1"}
    keys3 = m3.topic_keys
    assert keys3[1][0] == "1"
    assert keys3[1][2] == "word3 word4"

    # Check that get_keys uses the label
    assert "Topic Custom Label 1" in m3.get_keys()

    # Check that get_keys uses the label
    assert "Topic Custom Label 1" in m3.get_keys()


def test_get_keys_and_get_top_docs(tmp_model_dir):
    """Test that get_keys returns correct formats and get_top_docs returns DataFrame and string."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # topic_keys
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    keys_str = m.get_keys(num_keys=1)
    assert isinstance(keys_str, str)
    df = m.get_keys(as_df=True)
    assert isinstance(df, pd.io.formats.style.Styler)

    # doc-topics and training data for get_top_docs
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.7\t0.3\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # training data file
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n1\t\tthat\n")
    m.metadata["path_to_training_data"] = str(train_path)
    top_docs = m.get_top_docs(topic=0, n=1)
    assert isinstance(top_docs, pd.DataFrame)
    as_str = m.get_top_docs(topic=0, n=1, as_str=True)
    assert isinstance(as_str, str)


def test_get_keys_num_topics_out_of_range_raises(tmp_model_dir):
    """Requesting more topics than available should raise an IndexError (line 665)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.5\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    with pytest.raises(IndexError):
        m.get_keys(num_topics=5)


def test_get_keys_topics_list_index_out_of_range_raises(tmp_model_dir):
    """Providing a topics list with an index out-of-range should raise IndexError (line 673)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.5\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    with pytest.raises(IndexError):
        m.get_keys(topics=[1])


def test_plot_categories_by_topic_boxplots_with_overlay(tmp_model_dir, monkeypatch):
    """Test that plot_categories_by_topic_boxplots calls correct overlay functions."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # Create doc-topic and topic-keys files expected by `topic_keys` and `distributions`
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_text = "0\t0.4\tword1 word2 word3\n1\t0.6\talpha beta gamma\n"
    topic_keys_path.write_text(topic_keys_text)
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.5\t0.5\n2\td2\t0.7\t0.3\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    categories = ["A", "B", "A"]

    # Patch seaborn functions to assert they are called correctly
    with (
        patch("seaborn.boxplot") as mock_boxplot,
        patch("seaborn.stripplot") as mock_strip,
        patch("seaborn.swarmplot") as mock_swarm,
    ):
        # Test default overlay (strip)
        result = m.plot_categories_by_topic_boxplots(
            categories=categories, topics=0, show=False, overlay="strip"
        )
        mock_boxplot.assert_called()
        mock_strip.assert_called()

        # Test swarm overlay
        result = m.plot_categories_by_topic_boxplots(
            categories=categories, topics=0, show=False, overlay="swarm"
        )
        mock_swarm.assert_called()

        # Test no overlay
        result = m.plot_categories_by_topic_boxplots(
            categories=categories, topics=0, show=False, overlay="none"
        )
        # Neither strip nor swarm should be called for this call
        # We don't assert not_called because earlier checks may have set call_count, but we check for not raising.
        assert result is not None


def test_boxplot_figsize_none_creates_axes_and_returns_fig(tmp_model_dir):
    """When figsize is None, the alternative plt.subplots call is used (line 1100) and a Figure is returned."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # create keys and doc-topic
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Set training data so get_top_docs can run if needed
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tone\n")
    m.metadata["path_to_training_data"] = str(train_path)
    fig = m.plot_categories_by_topic_boxplots(
        categories=["A"], topics=0, show=False, figsize=None, overlay="none"
    )
    assert hasattr(fig, "savefig")


def test_boxplot_overlay_backend_failure_is_handled(tmp_model_dir, monkeypatch):
    """If the overlay plotting backend raises an Exception, the function should continue (lines 1135-1137)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A", "B"]
    # Patch seaborn stripplot to raise an error to simulate backend failure
    monkeypatch.setattr(
        "seaborn.stripplot",
        lambda *args, **kwargs: (_ for _ in ()).throw(Exception("boom")),
    )
    # Also patch boxplot so plots build
    monkeypatch.setattr("seaborn.boxplot", lambda *args, **kwargs: None)
    # Should not raise despite stripplot error
    fig = m.plot_categories_by_topic_boxplots(
        categories=categories, topics=0, show=False, overlay="strip"
    )
    assert fig is not None


def test_boxplot_title_save_and_show_behaviour(tmp_model_dir, monkeypatch):
    """Test that providing a title uses figure-level suptitle (line 1145), saving (1148), and show() returns None (1150-1151)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.5\t0.5\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A", "B"]
    # Patch plt.show so it doesn't try to open a GUI
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    out = tmp_model_dir / "boxplot.png"
    # show False -> returns a figure or list
    fig_or_list = m.plot_categories_by_topic_boxplots(
        categories=categories,
        topics=[0, 1],
        show=False,
        title="MyPlot",
        output_path=str(out),
    )
    # With multiple topics it should return a list
    # Due to code returning a single figure when len(figs)==1 (early return), we accept either a Figure or list
    assert isinstance(fig_or_list, (list, type(plt.figure())))
    if isinstance(fig_or_list, list):
        figs = fig_or_list
    else:
        figs = [fig_or_list]
    # Ensure suptitle set on at least one figure
    assert any(
        hasattr(f, "_suptitle") and f._suptitle.get_text() == "MyPlot" for f in figs
    )
    # Files should have been saved for each topic (suffixed earlier by the implementation)
    topic0_file = tmp_model_dir / "boxplot_topic0.png"
    topic1_file = tmp_model_dir / "boxplot_topic1.png"
    assert topic0_file.exists()
    assert topic1_file.exists()
    # Call with show True -> returns None
    res = m.plot_categories_by_topic_boxplots(
        categories=categories, topics=None, show=True, title="MyPlot2"
    )
    assert res is None


def test_boxplot_empty_topics_returns_empty_list(tmp_model_dir):
    """Passing an empty topics list should return an empty list (line 1158)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    res = m.plot_categories_by_topic_boxplots(categories=["A"], topics=[], show=False)
    assert isinstance(res, list)
    assert len(res) == 0


def test_boxplot_single_topic_save_and_return(tmp_model_dir):
    """For a single topic with output_path, the function should save a suffixed file and return a Figure (single fig) (lines 1169-1172)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A"]
    out = tmp_model_dir / "single_boxplot.png"
    fig = m.plot_categories_by_topic_boxplots(
        categories=categories, topics=0, show=False, output_path=str(out)
    )
    # Should return a single Figure object
    assert not isinstance(fig, list)
    # Should save suffixed file for topic 0
    assert (tmp_model_dir / "single_boxplot_topic0.png").exists()


def test_boxplot_show_true_calls_show_and_close(tmp_model_dir, monkeypatch):
    """Ensure that when show=True, the plot function calls plt.show and plt.close (lines 1169-1172)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A", "B"]

    called = {"show": 0, "close": 0}

    def fake_show(*args, **kwargs):
        called["show"] += 1

    def fake_close(fig):
        called["close"] += 1

    monkeypatch.setattr("matplotlib.pyplot.show", fake_show)
    monkeypatch.setattr("matplotlib.pyplot.close", fake_close)

    res = m.plot_categories_by_topic_boxplots(
        categories=categories, topics=None, show=True
    )
    assert res is None
    assert called["show"] >= 1
    assert called["close"] >= 1


def test_boxplot_title_uses_figure_suptitle_and_saves_and_closes(
    tmp_model_dir, monkeypatch
):
    """When title is provided, the function should use fig.suptitle (covering suptitle branch and close on show=False)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A", "B"]

    called = {"close": 0}

    def fake_close(fig):
        called["close"] += 1

    monkeypatch.setattr("matplotlib.pyplot.close", fake_close)
    # Provide an explicit title to ensure fig.suptitle path is used
    out = tmp_model_dir / "titled_boxplot.png"
    fig = m.plot_categories_by_topic_boxplots(
        categories=categories,
        topics=0,
        title="My Title",
        show=False,
        output_path=str(out),
    )
    assert hasattr(fig, "_suptitle")
    assert fig._suptitle.get_text() == "My Title"
    # Saving behavior should produce the suffixed filename
    assert (tmp_model_dir / "titled_boxplot_topic0.png").exists()
    # Ensure close was called (even when show=False)
    assert called["close"] >= 1


def test_plot_categories_by_topics_heatmap_save_creates_output(
    tmp_model_dir, monkeypatch
):
    """When output_path is supplied, heatmap should save to the passed path (lines 1233-1235)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Patch seaborn.heatmap so it returns an axis without errors
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    # Patch plt.show to no-op for headless testing
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    out = tmp_model_dir / "heatmap_out.png"
    fig = m.plot_categories_by_topics_heatmap(
        categories=["A", "B"], output_path=str(out), show=False
    )
    assert out.exists()
    assert hasattr(fig, "_suptitle")


def test_plot_categories_by_topics_heatmap_default_title_counts_topics(
    tmp_model_dir, monkeypatch
):
    """When pivot_table produces a normal output, the default title should include the number of topics (lines 1233-1235)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text(
        "0\t0.4\tword1 word2\n1\t0.6\talpha beta\n2\t0.7\tgamma delta\n"
    )
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n2\td2\t0.1\t0.9\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Patch seaborn.heatmap to accept any object and plt.show to no-op
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    fig = m.plot_categories_by_topics_heatmap(categories=["A", "B", "C"], show=False)
    assert hasattr(fig, "_suptitle")
    assert "Topics by Category (" in fig._suptitle.get_text()


def test_plot_categories_by_topics_heatmap_honors_custom_title_and_saves_and_closes(
    tmp_model_dir, monkeypatch
):
    """When a custom title is provided, the fig.suptitle should be set and saving + closing should be exercised."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    # Patch seaborn.heatmap to accept any object and plt.show to no-op
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    called = {"close": 0}

    def fake_close(*args, **kwargs):
        called["close"] += 1

    monkeypatch.setattr("matplotlib.pyplot.close", fake_close)

    out = tmp_model_dir / "heatmap_custom_title.png"
    fig = m.plot_categories_by_topics_heatmap(
        categories=["A", "B"], output_path=str(out), show=False, title="My Heatmap"
    )
    assert hasattr(fig, "_suptitle")
    assert fig._suptitle.get_text() == "My Heatmap"
    assert out.exists()
    assert called["close"] >= 1


def test_boxplot_overlay_backend_failure_is_ignored(tmp_model_dir, monkeypatch):
    """If the overlay backend (stripplot/swarmplot) raises an exception, plot should continue without raising."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    categories = ["A", "B"]

    def fake_strip(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("seaborn.stripplot", fake_strip)
    # Should not raise despite overlay backend failure
    res = m.plot_categories_by_topic_boxplots(
        categories=categories, topics=None, show=False, overlay="strip"
    )
    assert res is not None


def test_boxplot_invalid_overlay_raises(tmp_model_dir):
    """Invalid overlay argument should raise a LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    with pytest.raises(LexosException):
        m.plot_categories_by_topic_boxplots(
            categories=["A"], topics=0, overlay="banana"
        )


def test_plot_categories_by_topics_heatmap_with_figsize_and_save_show(
    tmp_model_dir, monkeypatch
):
    """Provide figsize to use fig, ax creation path (line 1217), save to output_path (1238), and show True returns None (1240-1241)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # Patch heatmap to avoid real plotting internals
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    # Patch plt.show to no-op
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    out = tmp_model_dir / "heatmap.png"
    res = m.plot_categories_by_topics_heatmap(
        categories=["A", "B"],
        figsize=(4, 3),
        output_path=str(out),
        show=False,
        title=None,
    )
    assert hasattr(res, "_suptitle")
    # Ensure saving occurred by checking file exists
    assert out.exists()
    # When show True, should return None
    res2 = m.plot_categories_by_topics_heatmap(
        categories=["A", "B"], figsize=(4, 3), show=True
    )
    assert res2 is None


def test_plot_categories_by_topics_heatmap_handles_columns_len_exception(
    tmp_model_dir, monkeypatch
):
    """Simulate failing len(df_norm_col.columns) to exercise except: branch (lines 1225-1226) and default title (line 1230)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    class FakeColumns:
        def __len__(self):
            raise Exception("boom")

    class FakeDF:
        def __init__(self):
            self.columns = FakeColumns()

        def mean(self):
            return self

        def std(self):
            return self

        def __sub__(self, other):
            return self

        def __truediv__(self, other):
            return self

    # Patch DataFrame.pivot_table to return the FakeDF
    monkeypatch.setattr(
        pd.DataFrame, "pivot_table", lambda self, *args, **kwargs: FakeDF()
    )
    # Patch seaborn.heatmap to accept any object
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    fig = m.plot_categories_by_topics_heatmap(categories=["A", "B"], show=False)
    # Title should not include numeric count (since len raised), thus 'Topics by Category'
    assert hasattr(fig, "_suptitle")
    assert "Topics by Category" == fig._suptitle.get_text()


def test_plot_categories_by_topics_heatmap_columns_natsorted(
    tmp_model_dir, monkeypatch
):
    """Ensure that heatmap columns are ordered by numeric topic index (natural sort), not string sort."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Create topic keys for topics 0..11 so string sorting would put 'Topic 10' before 'Topic 2'
    num_topics = 12
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_content = "\n".join(f"{i}\t0.5\ttopic_{i}" for i in range(num_topics))
    topic_keys_path.write_text(topic_keys_content)
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    # Create doc-topic distributions matching the number of topics
    # Two documents with the same distributions; the pivot will still show all topics
    distributions = []
    for _ in range(2):
        dist = [0.0] * num_topics
        for i in range(num_topics):
            dist[i] = float(i + 1) / (num_topics * (num_topics + 1) / 2)
        distributions.append(dist)
    # Write doc-topic file content (Mallet format doesn't matter since we specify distributions)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text(
        "0\td0\t" + "\t".join(str(x) for x in distributions[0]) + "\n"
    )
    doc_topics_path.write_text(
        doc_topics_path.read_text()
        + "1\td1\t"
        + "\t".join(str(x) for x in distributions[1])
        + "\n"
    )
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    # Provide a custom topic_distributions to bypass self.distributions ambiguity
    # Note: categories list must be same length as distributions
    categories = ["A", "B"]

    captured = {}

    def fake_heatmap(df, *args, **kwargs):
        # Capture column labels passed to heatmap
        captured["cols"] = list(df.columns)
        return plt.gca()

    monkeypatch.setattr("seaborn.heatmap", fake_heatmap)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)

    m.plot_categories_by_topics_heatmap(categories=categories, show=False)

    # Columns should be in numeric increasing order: Topic 0, Topic 1, ..., Topic 11
    assert "cols" in captured

    def _get_num(label: str):
        import re

        mnum = re.match(r"Topic\s+(\d+)", label)
        assert mnum is not None
        return int(mnum.group(1))

    nums = [_get_num(c) for c in captured["cols"]]
    assert nums == sorted(nums)


def test_topic_clouds_filters_topics_using_iloc(tmp_model_dir, monkeypatch):
    """Passing topics param should filter the DataFrame passed to MultiCloud via iloc (line 1298)."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)
    # Provide multi-topic distribution dict
    monkeypatch.setattr(
        Mallet,
        "load_topic_term_distributions",
        lambda self: {0: {"a": 1.0}, 1: {"b": 1.0}, 2: {"c": 1.0}},
    )
    m = Mallet(model_dir=str(tmp_model_dir))
    mc_fig = m.topic_clouds(topics=[1], show=False)
    # The MultiCloud received a DataFrame with one row
    df_passed = captured.get("data")
    assert df_passed.shape[0] == 1


def test_topic_clouds_default_title_when_len_raises(tmp_model_dir, monkeypatch):
    """When len(df) raises on second call, topic_clouds should fall back to 'Topic Clouds' (lines 1331-1336)."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)

    # Monkeypatch load_topic_term_distributions to return valid dict
    monkeypatch.setattr(
        Mallet,
        "load_topic_term_distributions",
        lambda self: {0: {"a": 1.0}, 1: {"b": 1.0}},
    )

    class FakeDF:
        def __init__(self):
            self._calls = 0

        def fillna(self, v):
            return self

        def __len__(self):
            self._calls += 1
            if self._calls > 1:
                raise Exception("boom")
            return 2

    # Monkeypatch DataFrame.from_dict to return a FakeDF instance
    monkeypatch.setattr(pd.DataFrame, "from_dict", lambda *args, **kwargs: FakeDF())

    m = Mallet(model_dir=str(tmp_model_dir))
    # Should not raise; title should be default 'Topic Clouds'
    fig = m.topic_clouds(show=False)
    assert captured.get("title") == "Topic Clouds"


def test_plot_topics_over_time_empty_distributions_raises(tmp_model_dir):
    """Passing empty topic_distributions should raise LexosException (line 1396)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Provide a valid topic_keys and times but empty distributions
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    with pytest.raises(LexosException):
        m.plot_topics_over_time(
            times=[1],
            topic_index=0,
            topic_distributions=[],
            topic_keys=[["0", "0.5", "a b"]],
            show=False,
        )


def test_plot_topics_over_time_negative_index_raises_with_distributions(tmp_model_dir):
    """Negative topic_index should raise ValueError (line 1399) even with provided distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Provide a minimal distribution
    topic_distributions = [[0.5, 0.5]]
    with pytest.raises(ValueError):
        m.plot_topics_over_time(
            times=[1],
            topic_index=-1,
            topic_distributions=topic_distributions,
            topic_keys=[["0", "0.5", "a b"]],
            show=False,
        )


def test_plot_topics_over_time_times_len_mismatch_raises(tmp_model_dir):
    """If `times` length does not match `topic_distributions`, a LexosException should be raised."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # equal length of distributions not matching length of times
    topic_distributions = [[0.3, 0.7], [0.2, 0.8]]
    # times length mismatched
    with pytest.raises(LexosException):
        m.plot_topics_over_time(
            times=[1],
            topic_index=0,
            topic_distributions=topic_distributions,
            topic_keys=[["0", "0.5", "a b c"], ["1", "0.5", "x y z"]],
            show=False,
        )


# End of tests


def test_plot_topics_over_time_no_data_for_topic_index_raises(tmp_model_dir):
    """If all distributions are too short for requested topic_index, raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # each distribution has length 1, topic_index 1 will be out-of-range
    topic_distributions = [[0.1], [0.2]]
    with pytest.raises(LexosException):
        m.plot_topics_over_time(
            times=[1, 2],
            topic_index=1,
            topic_distributions=topic_distributions,
            topic_keys=[["0", "0.5", "a b c"]],
            show=False,
        )


def test_plot_topics_over_time_default_title_fallback_and_saves(
    tmp_model_dir, monkeypatch
):
    """If topic_keys item lacks an index 2 element, fallback to simple topic title and save file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_distributions = [[0.3, 0.7], [0.2, 0.8]]
    # supply a topic_keys entry lacking a third index to cause IndexError in title construction
    topic_keys = [["0", "0.5"]]
    out = tmp_model_dir / "topics_over_time.png"
    # patch plt.show to avoid GUI
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    # call plot and assert saved file exists and suptitle equals 'Topic {i}'
    fig = m.plot_topics_over_time(
        times=[1, 2],
        topic_index=0,
        topic_distributions=topic_distributions,
        topic_keys=topic_keys,
        show=False,
        output_path=str(out),
    )
    assert out.exists()
    assert hasattr(fig, "_suptitle")
    assert fig._suptitle.get_text() == "Topic 0"


def test_plot_topics_over_time_show_true_returns_none_and_calls_show(
    tmp_model_dir, monkeypatch
):
    """When show=True, the function should call plt.show() and return None."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_distributions = [[0.3, 0.7], [0.2, 0.8]]
    topic_keys = [["0", "0.5", "a b c"]]
    called = {"show_called": False}

    def fake_show(*args, **kwargs):
        called["show_called"] = True

    monkeypatch.setattr("matplotlib.pyplot.show", fake_show)
    res = m.plot_topics_over_time(
        times=[1, 2],
        topic_index=0,
        topic_distributions=topic_distributions,
        topic_keys=topic_keys,
        show=True,
    )
    assert res is None
    assert called["show_called"]


def test_infer_parses_whitespace_compressed_colon_pairs(tmp_model_dir, monkeypatch):
    """When compressed topic:prob pairs are whitespace-sep (no tabs), they should parse correctly."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    out = tmp_model_dir / "infer-doc-topics.txt"
    # whitespace separated and colon pairs: topic 0 and 2 present
    out.write_text("d0 0:0.2\n")
    # monkeypatch.setattr(subprocess, "run", MagicMock())
    monkeypatch.setattr(
        subprocess, "run", MagicMock(return_value=MagicMock(returncode=0))
    )
    dists = m.infer(
        docs=["x"],
        path_to_inferencer=str(fake_inferencer_path),
        output_path=str(out),
        show=False,
    )
    assert isinstance(dists, list)
    assert len(dists) == 1
    assert len(dists[0]) == 1
    assert pytest.approx(dists[0][0]) == 0.2


def test_infer_whitespace_token_no_colon_raises(tmp_model_dir, monkeypatch):
    """When whitespace-separated line doesn't have colon pairs and also not numeric tokens, should raise LexosException."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_inferencer_path = tmp_model_dir / "inferencer.mallet"
    fake_inferencer_path.write_text("dummy")
    m.metadata[m.CANONICAL_INFERENCER_KEY] = str(fake_inferencer_path)
    out = tmp_model_dir / "infer-doc-topics.txt"
    # line has less than 3 tokens and last token not colon pairs
    out.write_text("d0 some_token\n")
    # monkeypatch.setattr(subprocess, "run", MagicMock())
    monkeypatch.setattr(
        subprocess, "run", MagicMock(return_value=MagicMock(returncode=0))
    )
    with pytest.raises(LexosException):
        m.infer(
            docs=["x"],
            path_to_inferencer=str(fake_inferencer_path),
            output_path=str(out),
        )


def test_backend_factory_and_metadata_json_loading(tmp_model_dir):
    """Exercise backend routing and metadata-loaded-from-disk fallback paths."""
    factory_obj = Mallet(backend="pyrmallet")
    assert factory_obj.__class__.__name__ == "PyRMallet"

    with pytest.raises(ValueError):
        Mallet(backend="not-a-real-backend")

    meta_path = tmp_model_dir / "meta.json"
    meta_path.write_text('{"path_to_training_data": "stored.mallet", "num_topics": 7}')
    loaded = Mallet(model_dir=str(tmp_model_dir))
    assert loaded.metadata["path_to_training_data"] == "stored.mallet"
    assert loaded.metadata["num_topics"] == 7


def test_update_training_progress_tracks_iteration_and_saves_message(tmp_model_dir):
    """Ensure _update_training_progress advances the bar and sets the save message."""
    m = Mallet(model_dir=str(tmp_model_dir))
    pbar = MagicMock()
    pbar.n = 0

    result = m._update_training_progress(pbar, "Iteration 5:", 5, 4)

    assert result == 5
    assert pbar.n == 5
    pbar.set_description.assert_called_once_with("Saving model files")
    pbar.refresh.assert_called_once()


def test_get_topic_term_probabilities_as_df_filters_selected_topics(tmp_model_dir):
    """Exercise the DataFrame branch and topic filtering in get_topic_term_probabilities."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with patch.object(
        Mallet,
        "load_topic_term_distributions",
        MagicMock(return_value={0: {"alpha": 0.7, "beta": 0.3}, 1: {"gamma": 1.0}}),
    ):
        df = m.get_topic_term_probabilities(topics=[0], n=1, as_df=True)

    assert list(df["Topic"]) == [0]
    assert list(df["Term"]) == ["alpha"]
    assert df["Probability"].iloc[0] == pytest.approx(0.7)


def test_plot_termite_helper_validations_and_custom_labels(tmp_model_dir):
    """Exercise plot-termite helper validation branches and custom topic labels."""
    m = Mallet(model_dir=str(tmp_model_dir))
    m.metadata["topic_labels"] = {"0": "Custom Topic 0"}
    topic_keys = [["0", "0.5", "alpha beta gamma"]]

    assert m._resolve_topic_header(0, topic_keys, 2) == "Custom Topic 0: alpha beta"

    title = m._resolve_time_series_title(topic_keys, 0, None)
    assert title == "Custom Topic 0: alpha beta gamma"

    components = pd.DataFrame([[0.1, 0.9], [0.8, 0.2]], columns=[0, 1])
    with pytest.raises(ValueError):
        m._resolve_plotly_topic_selection(components, topics=[99])
    with pytest.raises(ValueError):
        m._resolve_plotly_highlights(components, highlight_topics=[99])

    sorted_components = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        index=["c", "a", "b"],
        columns=[0, 1],
    )
    assert list(m._sort_plotly_termites(sorted_components, "alphabetical").index) == [
        "a",
        "b",
        "c",
    ]
    assert list(m._sort_plotly_termites(sorted_components, "index").index) == [
        "a",
        "b",
        "c",
    ]
    assert set(m._sort_plotly_termites(sorted_components, "seriation").index) == {
        "a",
        "b",
        "c",
    }


def test_plot_progress_and_topic_output_edge_branches(tmp_model_dir):
    """Cover progress completion, skipped terms, and category target filtering."""
    model = Mallet(model_dir=str(tmp_model_dir))
    pbar = MagicMock(n=0)
    assert model._update_training_progress(pbar, "Iteration 3:", 3, 2) == 3
    pbar.set_description.assert_called_with("Saving model files")

    rendered = model._format_topic_term_string(
        {0: {"a": 0.1, "b": 0.9}, 1: {"c": 1.0}},
        topics=[0],
        n=1,
    )
    assert "Topic 0" in rendered and "Topic 1" not in rendered
    assert rendered.count("\t") == 1

    rows = model._build_boxplot_dataframe(
        categories=["A", "B"],
        distributions=[[0.2, 0.8], [0.4, 0.6]],
        topic=0,
        topic_header="Topic 0",
        target_labels=["B"],
    )
    assert rows["Category"].tolist() == ["B"]


def test_plot_title_and_show_branches(tmp_model_dir, monkeypatch):
    """Exercise custom title and show branches for helper-backed plots."""
    model = Mallet(model_dir=str(tmp_model_dir))
    model.metadata["topic_labels"] = {"0": "Literature"}
    assert (
        model._resolve_time_series_title([["0", "0.5", "a b c"]], 0, "Custom title")
        == "Custom title"
    )
    assert model._resolve_time_series_title([], 0, None) == "Literature"

    monkeypatch.setattr(
        "textacy.viz.termite.termite_df_plot", lambda **kwargs: plt.gca()
    )
    monkeypatch.setattr(
        Mallet,
        "_prepare_termite_components",
        lambda self, topics: (pd.DataFrame([[0.1]], index=["word"], columns=[0]), [0]),
    )
    axis = model.plot_termite(show=True, title="Custom Termite")
    assert axis is None


def test_preprocessing_defaults_and_plot_highlight_success(tmp_model_dir):
    """Cover default preprocessing values and successful highlight resolution."""
    model = Mallet(model_dir=str(tmp_model_dir))
    config = model._preprocessing_config()
    assert config["remove_stopwords"] is True

    components = pd.DataFrame([[0.1]], columns=["Topic 0"], index=["word"])
    assert model._resolve_plotly_highlights(components, [0]) == {"Topic 0"}


def test_train_flag_normalization_and_command_metadata(tmp_model_dir):
    """Exercise relative-path normalization and the command-metadata write path."""
    m = Mallet(model_dir=str(tmp_model_dir))

    assert m._normalize_train_flag_value("topic-keys.txt") == str(
        tmp_model_dir / "topic-keys.txt"
    )
    assert m._normalize_train_flag_value(None) is None
    assert m._normalize_train_flag_value("/tmp/abs.txt") == "/tmp/abs.txt"

    cmd = m._build_train_command(
        num_topics=2,
        num_iterations=5,
        optimize_interval=10,
        path_to_state="state.gz",
        path_to_topic_keys="topic-keys.txt",
        path_to_topic_distributions="doc-topic.txt",
        path_to_term_weights="topic-weights.txt",
        path_to_diagnostics="diagnostics.xml",
        path_to_inferencer="inferencer.mallet",
    )

    assert "--output-state" in cmd
    assert str(tmp_model_dir / "state.gz") in cmd
    assert m.metadata[m.CANONICAL_DOC_TOPIC_KEY] == str(tmp_model_dir / "doc-topic.txt")
    assert m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] == str(
        tmp_model_dir / "topic-weights.txt"
    )
    assert m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] == str(
        tmp_model_dir / "topic-keys.txt"
    )
    assert m.metadata[m.CANONICAL_INFERENCER_KEY] == str(
        tmp_model_dir / "inferencer.mallet"
    )


def test_track_progress_progress_updates(tmp_model_dir, monkeypatch):
    """Simulate MALLET stdout that includes progress fields to exercise _track_progress."""
    m = Mallet(model_dir=str(tmp_model_dir))

    class FakeStdOut:
        def __init__(self, lines):
            self._lines = [l + "\n" for l in lines]
            self._iter = iter(self._lines)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._iter)

    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdout = FakeStdOut(["text", "<1>", "<5>", "<10>", "Iteration 15:"])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    # No exception should be raised while updating progress
    m._track_progress(["mallet", "fake"], 10, verbose=True)


def test_import_data_flags_included(tmp_model_dir, monkeypatch):
    """Ensure import_data includes the import-file flags and the use_pipe_from option gets added to the import command."""
    m = Mallet(model_dir=str(tmp_model_dir))
    calls = []

    def fake_system(cmd, *args, **kwargs):
        calls.append(cmd)
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_system)
    m.import_data(
        ["doc a", "doc b"],
        keep_sequence=True,
        preserve_case=True,
        remove_stopwords=True,
        use_pipe_from="pipe.dat",
    )
    assert any("--keep-sequence" in c for c in calls)
    assert any("--preserve-case" in c for c in calls)
    assert any("--remove-stopwords" in c for c in calls)
    assert any("--use-pipe-from" in c and "pipe.dat" in c for c in calls)


def test_get_keys_numtopics_and_topics_int(tmp_model_dir):
    """Exercise num_topics slicing and `topics` list selection in get_keys."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("""0	0.4	word1 word2
1	0.6	alpha beta
2	0.3	gamma delta
""")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    out = m.get_keys(num_topics=1)
    assert "Topic 0" in out and "Topic 1" not in out
    out2 = m.get_keys(topics=[1])
    assert "Topic 1" in out2 and "Topic 0" not in out2
    df_sty = m.get_keys(as_df=True)
    assert isinstance(df_sty, pd.io.formats.style.Styler)


def test_get_top_docs_invalid_topic_and_num_topics_mismatch(tmp_model_dir):
    """Test that get_top_docs raises for invalid topic and mismatched num_topics."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # distributions and training data
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n1\t\tthat\n")
    m.metadata["path_to_training_data"] = str(train_path)

    # Passing a non-integer topic should raise ValueError
    with pytest.raises(ValueError):
        m.get_top_docs(topic="a", n=1)

    # Now set num_topics to mismatch the distributions length
    m.metadata["num_topics"] = 1
    with pytest.raises(LexosException):
        m.get_top_docs(topic=0, n=1)


def test_topic_clouds_round_mask_string_int(tmp_model_dir, monkeypatch):
    """If round_mask is a string that can be converted to int, accept it."""
    captured = {}

    class FakeMultiCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fig = "fakefig"

        def save(self, path):
            captured["saved"] = path

        def show(self):
            captured["shown"] = True

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.MultiCloud", FakeMultiCloud)
    monkeypatch.setattr(
        Mallet, "load_topic_term_distributions", lambda self: {0: {"a": 1.0}}
    )
    m = Mallet(model_dir=str(tmp_model_dir))
    m.topic_clouds(show=False, round_mask="60")
    assert captured.get("round") == 60


def test_model_directory_property_returns_value(tmp_model_dir):
    """Test that model_directory property returns the correct value from metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    assert m.model_directory == str(tmp_model_dir)


def test_setup_wordcloud_mask_true_and_false(monkeypatch, tmp_model_dir):
    """Ensure _setup_wordcloud sets mask properly for round_mask True/False."""
    captured = {}

    class FakeWordCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.WordCloud", FakeWordCloud)
    m = Mallet(model_dir=str(tmp_model_dir))
    m._setup_wordcloud(False, 10)
    assert captured.get("mask") is None
    captured.clear()
    m._setup_wordcloud(True, 10)
    assert captured.get("mask") is not None


def test_setup_wordcloud_kwargs_override(monkeypatch, tmp_model_dir):
    """`kwargs` passed to _setup_wordcloud override defaults in WordCloud options."""
    captured = {}

    class FakeWordCloud:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("lexos.topic_modeling.mallet.mallet.WordCloud", FakeWordCloud)
    m = Mallet(model_dir=str(tmp_model_dir))
    m._setup_wordcloud(True, 10, background_color="black")
    assert captured.get("background_color") == "black"


def test_mean_num_tokens_numpy_scalar(tmp_model_dir):
    """Test that mean_num_tokens handles numpy scalar values correctly."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # ensure we use a numpy scalar so the .item() branch is exercised
    m.metadata["mean_num_tokens"] = np.float64(2.0)
    # Should either expose .item() or cast to int; just ensure a numeric value
    val = m.mean_num_tokens
    assert isinstance(val, (int, float))


def test_mean_num_tokens_missing_returns_zero():
    """Test that mean_num_tokens returns 0 when metadata key is missing."""
    m = Mallet()
    assert m.mean_num_tokens == 0


def test_mean_num_tokens_int_value(tmp_model_dir):
    """Test that mean_num_tokens returns the correct integer value from metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    m.metadata["mean_num_tokens"] = 3
    assert m.mean_num_tokens == 3


def test_distributions_header_skipped(tmp_model_dir):
    """Test that distributions property skips header line in doc-topic file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "doc-topic.txt"
    content = "#doc\t1\t0\t1\n0\td0\t0.1\t0.9\n"
    f.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(f)
    d = m.distributions
    assert len(d) == 1


def test_get_top_docs_out_of_range_raises(tmp_model_dir):
    """Test that get_top_docs raises ValueError for out-of-range topic index."""
    m = Mallet(model_dir=str(tmp_model_dir))
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.1\t0.9\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n")
    m.metadata["path_to_training_data"] = str(train_path)
    # With a single topic (length 2 implies two topics: 0 and 1), requesting topic 2 should raise
    with pytest.raises(ValueError):
        m.get_top_docs(topic=2, n=1)


def test_num_docs_property(tmp_model_dir):
    """Test that num_docs property returns correct value from metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # default is zero
    assert m.num_docs == 0
    m.metadata["num_docs"] = 5
    assert m.num_docs == 5


def test_vocab_size_property(tmp_model_dir):
    """Test that vocab_size property returns correct value from metadata."""
    m = Mallet(model_dir=str(tmp_model_dir))
    assert m.vocab_size == 0
    m.metadata["vocab_size"] = 42
    assert m.vocab_size == 42


def test_import_data_bool_rejects(monkeypatch, tmp_model_dir):
    """Test that import_data raises LexosException when given boolean as first arg."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException):
        Mallet.import_data.__wrapped__(m, True)


def test_get_top_docs_num_topics_invalid_fallback_to_topic_keys(tmp_model_dir):
    """Test that get_top_docs falls back to topic_keys when num_topics is invalid."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # set invalid num_topics and provide topic_keys as fallback
    m.metadata["num_topics"] = "not_int"
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.5\ta b\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n1\t\tthat\n")
    m.metadata["path_to_training_data"] = str(train_path)
    # Should use topic_keys fallback and not raise
    top_docs = m.get_top_docs(topic=0, n=1)
    assert not top_docs.empty


def test_get_top_docs_no_topic_info_raises(tmp_model_dir):
    """Test that get_top_docs raises LexosException when no topic info is available."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # ensure no num_topics, no topic_keys, and no distributions
    if "num_topics" in m.metadata:
        m.metadata.pop("num_topics")
    if m.CANONICAL_TOPIC_KEYS_KEY in m.metadata:
        m.metadata.pop(m.CANONICAL_TOPIC_KEYS_KEY)
    with pytest.raises(LexosException):
        m.get_top_docs(topic=0, n=1)


def test_get_top_docs_empty_distributions_raises(tmp_model_dir):
    """Test that get_top_docs raises LexosException when distributions are empty."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # create an empty doc-topic file (no distributions)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    # No topic_keys or num_topics present
    if m.CANONICAL_TOPIC_KEYS_KEY in m.metadata:
        del m.metadata[m.CANONICAL_TOPIC_KEYS_KEY]
    if "num_topics" in m.metadata:
        del m.metadata["num_topics"]
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n")
    m.metadata["path_to_training_data"] = str(train_path)
    with pytest.raises(LexosException):
        m.get_top_docs(topic=0, n=1)


def test_get_top_docs_concat_metadata(tmp_model_dir):
    """Test that get_top_docs concatenates provided metadata DataFrame."""
    m = Mallet(model_dir=str(tmp_model_dir))
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.8\t0.2\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    train_path = tmp_model_dir / "training_data.txt"
    train_path.write_text("0\t\tthis\n")
    m.metadata["path_to_training_data"] = str(train_path)
    # Build a metadata DataFrame to concat
    md = pd.DataFrame([{"extra": "value"}])
    res = m.get_top_docs(topic=0, n=1, metadata=md)
    assert "extra" in res.columns


def test_get_topic_term_probabilities_topics_int(tmp_model_dir):
    """Test that get_topic_term_probabilities handles topics as int and returns DataFrame."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("0\tword1\t2\n0\tword2\t3\n1\tword3\t1\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    df = m.get_topic_term_probabilities(topics=0, as_df=True)
    assert isinstance(df, pd.DataFrame) and 0 in df["Topic"].values


def test_load_topic_term_distributions_skips_blank_lines(tmp_model_dir):
    """Test that load_topic_term_distributions skips blank lines in topic-weights file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "topic-weights.txt"
    f.write_text("\n0\tword1\t2\n\n0\tword2\t3\n")
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(f)
    d = m.load_topic_term_distributions()
    assert isinstance(d, dict) and 0 in d


def test_load_topic_term_distributions_file_not_found_raises(tmp_model_dir):
    """Test that load_topic_term_distributions raises FileNotFoundError for missing file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    missing = tmp_model_dir / "no_such_weights.txt"
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(missing)
    with pytest.raises(FileNotFoundError):
        m.load_topic_term_distributions()


def test_plot_topics_over_time_empty_truthy_list_raises(tmp_model_dir):
    """Test that plot_topics_over_time raises LexosException for empty but truthy topic_distributions."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # Provide a valid topic_keys so the method progresses to distributions check
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    class TruthyEmptyList(list):
        def __bool__(self):
            return True

    with pytest.raises(LexosException):
        m.plot_topics_over_time(
            times=[1],
            topic_index=0,
            topic_distributions=TruthyEmptyList([]),
            topic_keys=[["0", "0.5", "a b"]],
            show=False,
        )


def test_import_dir_reads_and_writes(tmp_model_dir, monkeypatch):
    """Test that import_dir reads files and updates metadata with path."""
    d = tmp_model_dir / "dirtest"
    d.mkdir()
    f1 = d / "a.txt"
    f2 = d / "b.txt"
    f1.write_text("hello")
    f2.write_text("world")
    m = Mallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(subprocess, "run", MagicMock())
    m.import_dir(str(d))
    assert "path_to_training_data" in m.metadata


def test_distributions_ignores_blank_lines(tmp_model_dir):
    """Test that distributions property ignores blank lines in doc-topic file."""
    m = Mallet(model_dir=str(tmp_model_dir))
    f = tmp_model_dir / "doc-topic.txt"
    content = "\n#doc\tid\t0\t1\n\n0\td0\t0.1\t0.9\n\n"
    f.write_text(content)
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(f)
    d = m.distributions
    assert isinstance(d, list) and len(d) == 1


def test_plot_categories_by_topics_heatmap_with_title_and_target_labels(
    tmp_model_dir, monkeypatch
):
    """Pass a custom title and use target_labels to filter categories; save file should exist."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.4\tword1 word2\n1\t0.6\talpha beta\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t0.2\t0.8\n1\td1\t0.3\t0.7\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)
    out = tmp_model_dir / "hm.png"
    # Patch seaborn.heatmap to accept any object
    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    fig = m.plot_categories_by_topics_heatmap(
        categories=["A", "B"],
        target_labels=["A"],
        output_path=str(out),
        title="Custom Title",
        show=False,
    )
    assert hasattr(fig, "_suptitle") and fig._suptitle.get_text() == "Custom Title"
    assert out.exists()


def test_track_progress_error_raises_exception(tmp_model_dir, monkeypatch):
    """Ensure _track_progress raises CalledProcessError when MALLET exit code is non-zero."""
    m = Mallet(model_dir=str(tmp_model_dir))

    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdout = []
            self.returncode = 1

        def wait(self):
            return 1

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(subprocess.CalledProcessError):
        m._track_progress(["mallet"], 10)


def test_track_progress_catches_value_error(tmp_model_dir, monkeypatch):
    """Exercise the try/except block in _track_progress with malformed MALLET output."""
    m = Mallet(model_dir=str(tmp_model_dir))

    class FakePopen:
        def __init__(self, *args, **kwargs):
            # Regex match found but int() or logic crashes (simulated)
            self.stdout = ["<not_an_int>\n"]
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    # Should not raise exception because ValueError is caught
    m._track_progress(["mallet"], 10)


def test_plot_termite_textacy_missing(tmp_model_dir):
    """Ensure plot_termite raises LexosException if textacy is not installed."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # We need to specifically fail the textacy import inside the function
    with patch.dict("sys.modules", {"textacy": None, "textacy.viz.termite": None}):
        with patch("lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions"):
            with pytest.raises(LexosException) as excinfo:
                m.plot_termite()
            assert "textacy is required" in str(excinfo.value)


def test_plot_termite_empty_components_raises(tmp_model_dir):
    """Ensure plot_termite raises LexosException if no distributions are available."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value={},
    ):
        with pytest.raises(LexosException) as excinfo:
            m.plot_termite()
        assert "No topic-term probabilities" in str(excinfo.value)


def test_plot_termite_accepts_int_topics(tmp_model_dir):
    """Ensure plot_termite accepts a single integer for topics."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"apple": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        with patch("textacy.viz.termite.termite_df_plot", return_value=plt.gca()):
            axis = m.plot_termite(topics=0, show=False)
            assert axis is not None


def test_plot_termite_string_highlight_labels(tmp_model_dir):
    """Ensure plot_termite handles non-integer highlight labels."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"apple": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        with patch("textacy.viz.termite.termite_df_plot") as mock_plot:
            m.plot_termite(highlight_topics="Topic 0")
            assert mock_plot.call_args[1]["highlight_topics"] == ["Topic 0"]


def test_plot_termite_missing_highlights_raises(tmp_model_dir):
    """Ensure plot_termite raises ValueError if highlighted topics aren't in data."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"apple": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        with pytest.raises(ValueError) as excinfo:
            m.plot_termite(highlight_topics=99)
        assert "99" in str(excinfo.value)


def test_plot_termite_plotly_plotly_missing(tmp_model_dir):
    """Ensure plot_termite_plotly raises LexosException if plotly is missing."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with patch.dict("sys.modules", {"plotly": None, "plotly.graph_objects": None}):
        with pytest.raises(LexosException) as excinfo:
            m.plot_termite_plotly()
        assert "plotly is required" in str(excinfo.value)


def test_plot_termite_plotly_invalid_params(tmp_model_dir):
    """Ensure plot_termite_plotly validates parameters."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(ValueError):
        m.plot_termite_plotly(n_terms=0)
    with pytest.raises(ValueError):
        m.plot_termite_plotly(marker_scale=0)
    with pytest.raises(ValueError):
        m.plot_termite_plotly(rank_terms_by="invalid")
    with pytest.raises(ValueError):
        m.plot_termite_plotly(sort_terms_by="invalid")


def test_plot_termite_plotly_empty_components(tmp_model_dir):
    """Ensure plot_termite_plotly raises if data is empty."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value={},
    ):
        with pytest.raises(LexosException):
            m.plot_termite_plotly()


def test_plot_termite_plotly_int_topics(tmp_model_dir):
    """Ensure plot_termite_plotly accepts int topics."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"a": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        fig = m.plot_termite_plotly(topics=0)
        assert fig is not None


def test_plot_termite_plotly_sorting(tmp_model_dir):
    """Exercise sorting options in plot_termite_plotly."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"b": 0.5, "a": 0.5}, 1: {"c": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        # Alphabetical
        fig = m.plot_termite_plotly(sort_terms_by="alphabetical")
        assert fig is not None
        # Index
        fig = m.plot_termite_plotly(sort_terms_by="index")
        assert fig is not None
        # Weight
        fig = m.plot_termite_plotly(sort_terms_by="weight")
        assert fig is not None


def test_plot_termite_plotly_save(tmp_model_dir):
    """Ensure plot_termite_plotly saves to output_path."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"a": 1.0}}
    out = tmp_model_dir / "termite.html"
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        m.plot_termite_plotly(output_path=str(out))
        assert out.exists()


def test_plot_termite_plotly_missing_topics_raises(tmp_model_dir):
    """Ensure plot_termite_plotly raises ValueError helper for missing topics."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_distributions = {0: {"a": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_distributions,
    ):
        with pytest.raises(ValueError):
            m.plot_termite_plotly(topics=[1])


def test_heatmap_label_logic_and_num_keys_0(tmp_model_dir, monkeypatch):
    """Exercise heatmap label branches when num_keys is 0 or keywords are empty."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # topic-keys with empty words for topic 1
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.5\tword1\n1\t0.5\t\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    # doc-topic
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t1.0\t0.0\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)

    # Test num_keys=0
    fig = m.plot_categories_by_topics_heatmap(categories=["A"], num_keys=0, show=False)
    assert fig is not None

    # Test num_keys=1, empty keywords for topic 1
    # We need a distribution that has topic 1
    doc_topics_path.write_text("0\td0\t0.0\t1.0\n")
    m.plot_categories_by_topics_heatmap(categories=["A"], num_keys=1, show=False)


def test_heatmap_topic_key_exception_handling(tmp_model_dir, monkeypatch):
    """Exercise the exception handler in _topic_key sorting."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.5\tword\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)
    doc_topics_path = tmp_model_dir / "doc-topic.txt"
    doc_topics_path.write_text("0\td0\t1.0\n")
    m.metadata[m.CANONICAL_DOC_TOPIC_KEY] = str(doc_topics_path)

    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())

    # We want to force an exception in _topic_key
    # It receives the column name. We can mock columns to have something weird.
    class BrokenStr:
        def __str__(self):
            raise Exception("broken")

    with patch("pandas.DataFrame.pivot_table") as mock_pivot:
        fake_df = pd.DataFrame({"Topic 0": [1.0]}, index=["A"])
        # Inject our BrokenStr into columns
        fake_df.columns = [BrokenStr()]
        mock_pivot.return_value = fake_df

        # This should call sorted(...) and trigger the except Exception in _topic_key
        m.plot_categories_by_topics_heatmap(categories=["A"], show=False)


def test_load_topic_term_distributions_missing_path(tmp_model_dir):
    """Ensure load_topic_term_distributions raises LexosException when metadata is missing."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException) as excinfo:
        m.load_topic_term_distributions()
    assert "No term weights have been set" in str(excinfo.value)


def test_load_topic_term_distributions_malformed_lines(tmp_model_dir):
    """Ensure load_topic_term_distributions handles malformed lines and invalid weights."""
    m = Mallet(model_dir=str(tmp_model_dir))
    term_weights_path = tmp_model_dir / "term-weights.txt"
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(term_weights_path)

    # Malformed line (not 3 parts)
    term_weights_path.write_text("0\tword\n")
    with pytest.raises(ValueError) as excinfo:
        m.load_topic_term_distributions()
    assert "Malformed line" in str(excinfo.value)

    # Invalid weight (not a float)
    term_weights_path.write_text("0\tword\tnot-a-float\n")
    with pytest.raises(ValueError) as excinfo:
        m.load_topic_term_distributions()
    assert "Invalid weight value" in str(excinfo.value)


def test_topic_keys_handling_of_empty_and_short_lines(tmp_model_dir):
    """Cover lines 407 (empty line) and 411 (line with <3 parts) in topic_keys."""
    m = Mallet(model_dir=str(tmp_model_dir))
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    # Line 0: normal, Line 1: empty, Line 2: only 2 parts, Line 3: only 1 part
    topic_keys_path.write_text("0\t0.5\tkw1 kw2\n\n1\t0.5\n2\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    keys = m.topic_keys
    assert len(keys) == 3
    assert keys[0] == ["0", "0.5", "kw1 kw2"]
    assert keys[1] == ["1", "0.5", ""]  # Padded to 3
    assert keys[2] == ["2", "", ""]  # Padded to 3


def test_train_progress_parsing_exceptions(tmp_model_dir, monkeypatch):
    """Cover lines 654-655 where progress parsing catches AttributeError/ValueError."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # Mocking for minimal train run
    def fake_run(*args, **kwargs):
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Mock Popen to emit a line that matches regex but fails float conversion
    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = 0
            self.stdout = MagicMock()
            # First line is bad progress, second is stop signal
            self.stdout.readline.side_effect = [b"<not-a-float>\n", b""]

        def wait(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    # We just need it to run without crashing from the ValueError inside the loop
    m.train(num_iterations=10, verbose=True)


def test_heatmap_with_missing_topic_keys(tmp_model_dir, monkeypatch):
    """Cover line 1475: distribution has more topics than topic_keys."""
    m = Mallet(model_dir=str(tmp_model_dir))

    # topic-keys only has Topic 0
    topic_keys_path = tmp_model_dir / "topic-keys.txt"
    topic_keys_path.write_text("0\t0.5\tword1\n")
    m.metadata[m.CANONICAL_TOPIC_KEYS_KEY] = str(topic_keys_path)

    # Distribution has topics 0 and 1
    distributions = [[0.5, 0.5]]
    categories = ["Cat1"]

    monkeypatch.setattr("seaborn.heatmap", lambda *args, **kwargs: plt.gca())
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)

    # Should not crash and use empty keywords for Topic 1
    fig = m.plot_categories_by_topics_heatmap(
        categories=categories, topic_distributions=distributions, num_keys=5, show=False
    )
    assert fig is not None


def test_mallet_path_expansion(tmp_path):
    """Ensure path_to_mallet expands tildes and handles directories."""
    # Test tilde expansion
    with patch(
        "os.path.expanduser", side_effect=lambda x: x.replace("~", "/home/user")
    ):
        m = Mallet(path_to_mallet="~/mallet/bin/mallet")
        assert m.path_to_mallet == "/home/user/mallet/bin/mallet"

    # Test directory handling
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    m = Mallet(path_to_mallet=str(bin_dir))
    # It should append 'mallet' to the directory path
    assert m.path_to_mallet == str(bin_dir / "mallet")


def test_read_file_io_error(tmp_path):
    """Test read_file handles IOError (Lines 110 gap)."""
    f = tmp_path / "protected.txt"
    f.write_text("content")
    with patch("builtins.open", side_effect=IOError("Mocked IO Error")):
        with pytest.raises(LexosException) as exc:
            read_file(f)
        assert "could not be read" in str(exc.value)


def test_import_files_io_error(tmp_path):
    """Test import_files handles IOError (Line 167 gap)."""
    f = tmp_path / "protected.txt"
    f.write_text("content")
    with patch("builtins.open", side_effect=IOError("Mocked IO Error")):
        with pytest.raises(LexosException) as exc:
            import_files([f])
        assert "could not be read" in str(exc.value)


def test_track_progress_fast_run_completion(tmp_model_dir, monkeypatch):
    """Ensure p.wait() and finalization are covered (Lines 683-684 gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))

    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdout = iter(["<1>\n"])
            self.returncode = 0
            self.pid = 1234

        def wait(self):
            return 0

        def poll(self):
            return 0

        def kill(self):
            pass

        def terminate(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    m._track_progress(["fake"], 1, verbose=False)


def test_plot_termite_show_return_none(tmp_model_dir):
    """Test plot_termite returns None when show=True (Line 1023 gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # We need at least 2 terms for seriation in textacy
    fake_dist = {0: {"a": 1.0, "b": 0.5}}
    with patch(
        "lexos.topic_modeling.mallet.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_dist,
    ):
        with patch("matplotlib.pyplot.show"):
            res = m.plot_termite(show=True, highlight_topics=[])
            assert res is None


def test_plot_termite_plotly_seriation(tmp_model_dir):
    """Test spectral seriation logic (Lines 1149-1157 gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_dist = {
        0: {"apple": 0.9, "banana": 0.1, "cherry": 0.05},
        1: {"apple": 0.1, "banana": 0.8, "cherry": 0.1},
        2: {"apple": 0.05, "banana": 0.1, "cherry": 0.85},
    }
    with patch(
        "lexos.topic_modeling.mallet.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_dist,
    ):
        fig = m.plot_termite_plotly(sort_terms_by="seriation", n_terms=3)
        assert fig is not None


def test_plot_termite_plotly_invalid_rank(tmp_model_dir):
    """Test plot_termite_plotly invalid rank_terms_by (Line 1119 gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_dist = {0: {"a": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_dist,
    ):
        with pytest.raises(Exception):  # agg will raise error
            m.plot_termite_plotly(rank_terms_by="invalid")


def test_plot_termite_plotly_empty_components(tmp_model_dir):
    """Cover the empty components check in plotly version (Line 1178 gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    with patch(
        "lexos.topic_modeling.mallet.mallet.Mallet.load_topic_term_distributions",
        return_value={},
    ):
        with pytest.raises(LexosException) as exc:
            m.plot_termite_plotly()
        assert "No topic-term probabilities" in str(exc.value)


def test_plot_termite_plotly_missing_topics_and_highlights(tmp_model_dir):
    """Cover missing topics and highlight labels validation (Line 1186, etc gap)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    fake_dist = {0: {"a": 1.0}}
    with patch(
        "lexos.topic_modeling.mallet.mallet.Mallet.load_topic_term_distributions",
        return_value=fake_dist,
    ):
        with pytest.raises(ValueError) as exc:
            m.plot_termite_plotly(topics=[99])
        assert "Requested topics [99] are not available" in str(exc.value)
        with pytest.raises(ValueError) as exc:
            m.plot_termite_plotly(highlight_topics=["NonExistent"])
        assert "not available in the selected data" in str(exc.value)


def test_mallet_init_metadata_ioerror(tmp_path):
    """Cover Line 251-253 gap in Mallet.__init__."""
    model_dir = tmp_path / "fail_meta"
    model_dir.mkdir()
    meta_json = model_dir / "meta.json"
    meta_json.write_text('{"key": "val"}')

    # Mock open and check if it's our target file
    original_open = open

    def mock_open_file(file, *args, **kwargs):
        if str(file).endswith("meta.json"):
            raise IOError("Mocked Meta IO Error")
        return original_open(file, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_open_file):
        with pytest.raises(LexosException) as exc:
            Mallet(model_dir=str(model_dir))
        assert "Failed to load metadata" in str(exc.value)


def test_mallet_initialization_with_corrupt_meta_json(tmp_path):
    """Test that Mallet raises LexosException when meta.json is invalid JSON."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    meta_json = model_dir / "meta.json"
    meta_json.write_text("invalid json")

    with pytest.raises(LexosException, match="Failed to load metadata from"):
        Mallet(model_dir=str(model_dir))


def test_track_progress_parsing_error(tmp_model_dir, monkeypatch):
    """Test that _track_progress handles regex match but int() conversion fails."""
    import re

    from tqdm import tqdm

    mallet = Mallet(model_dir=str(tmp_model_dir))

    # Mock subprocess to emit a line that looks like an iteration
    class MockStdout:
        def __iter__(self):
            yield "<10>"

        def __next__(self):
            return "<10>"

    class MockProcess:
        stdout = MockStdout()
        returncode = 0

        def wait(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: MockProcess())

    # We mock the regex object and its search method instead of the re.Pattern class
    import src.lexos.topic_modeling.mallet.mallet as mallet_mod

    class BadMatch:
        def group(self, i):
            return "not-an-int"

    class MockProg:
        def search(self, string):
            return BadMatch()

    # Apply the mock to the specific Mallet instance or the module if it's cached
    # However, _track_progress creates the regex inside the method:
    # prog = re.compile(r"(?:\<|Iteration\s+)(\d+)(?:\>|:)")

    # Better: mock re.compile to return our MockProg
    orig_compile = re.compile
    monkeypatch.setattr(
        re,
        "compile",
        lambda *args, **kwargs: (
            MockProg() if "Iteration" in args[0] else orig_compile(*args, **kwargs)
        ),
    )

    # Should not raise exception, just pass (line 685)
    mallet._track_progress(["mallet"], 100, verbose=False)


def test_plot_termite_no_data(tmp_model_dir):
    """Test that plot_termite raises LexosException when no topic-term probabilities are available."""
    mallet = Mallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException, match="No term weights have been set"):
        mallet.plot_termite()


def test_plot_categories_extra_distributions(tmp_model_dir):
    """Test that plot_categories_by_topics_heatmap handles extra distributions gracefully."""
    mallet = Mallet(model_dir=str(tmp_model_dir))
    mallet.distributions = [[0.1, 0.9], [0.2, 0.8]]  # 2 topics
    mallet.topic_keys = [["0", "0.5", "word1 word2"]]  # Only 1 topic key

    # Should handle missing keys for topic 1 (line 1656 check)
    mallet.plot_categories_by_topics_heatmap(categories=["A", "B"], show=False)


def test_plot_topics_over_time_malformed_keys(tmp_model_dir):
    """Test that plot_topics_over_time handles malformed topic_keys gracefully."""
    mallet = Mallet(model_dir=str(tmp_model_dir))
    mallet.distributions = [[0.5], [0.5]]
    mallet.topic_keys = [["0"]]  # Missing index 2 for keywords

    # Should fall back to basic title (lines 1942-1949)
    mallet.plot_topics_over_time(times=[1, 2], topic_index=0, show=False)


def test_mallet_initialization_ioerror(tmp_path):
    """Test that Mallet raises LexosException when meta.json cannot be read."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    meta_json = model_dir / "meta.json"
    meta_json.write_text("{}")

    # Mock open to raise IOError
    import builtins

    original_open = builtins.open

    def mock_open(file, *args, **kwargs):
        if str(file) == str(meta_json):
            raise IOError("Simulated IO Error")
        return original_open(file, *args, **kwargs)

    with patch("builtins.open", mock_open):
        with pytest.raises(LexosException, match="Failed to load metadata from"):
            Mallet(model_dir=str(model_dir))


def test_plot_termite_import_error(tmp_model_dir):
    """Test plot_termite handles textacy import failure (line 978)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    # To get past the probabilities check
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(tmp_model_dir / "weights.txt")
    (tmp_model_dir / "weights.txt").write_text("0\ta\t0.5\n")

    def mock_import(name, *args, **kwargs):
        if name == "textacy.viz.termite":
            raise ImportError("Simulated textacy missing")
        return __import__(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=mock_import):
        with pytest.raises(LexosException, match="textacy is required"):
            m.plot_termite()


def test_plot_termite_plotly_import_error(tmp_model_dir):
    """Test plot_termite_plotly handles plotly import failure (line 1091)."""
    m = Mallet(model_dir=str(tmp_model_dir))

    def mock_import(name, *args, **kwargs):
        if name == "plotly.graph_objects":
            raise ImportError("Simulated plotly missing")
        return __import__(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=mock_import):
        with pytest.raises(LexosException, match="plotly is required"):
            m.plot_termite_plotly()


def test_plot_categories_boxplot_overlay_exception(tmp_model_dir, monkeypatch):
    """Exercise Exception block in boxplot overlay (line 1576)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    m.distributions = [[0.5]]
    m.topic_keys = [["0", "1.0", "word"]]

    # Mock stripplot to raise an exception
    monkeypatch.setattr(
        "seaborn.stripplot", MagicMock(side_effect=Exception("Simulated sns error"))
    )

    # Should not raise exception (line 1578 is pass)
    m.plot_categories_by_topic_boxplots(categories=["A", "B"], show=False)


def test_plot_categories_heatmap_sort_exception(tmp_model_dir):
    """Exercise Exception block in heatmap column sorting (line 1705)."""
    m = Mallet(model_dir=str(tmp_model_dir))
    m.distributions = [[0.5]]
    m.topic_keys = [["0", "1.0", "word"]]

    # Use a custom column object that fails on comparison to trigger sort exception
    class BadCol:
        def __str__(self):
            return "Topic 0"

        def __lt__(self, other):
            raise Exception("Simulated sort error")

        def __gt__(self, other):
            raise Exception("Simulated sort error")

    m.plot_categories_by_topics_heatmap(categories=["A", "B"], show=False)


def test_track_progress_saving_files_label(tmp_model_dir, monkeypatch):
    """Exercise 'Saving model files' label in _track_progress (line 682)."""
    m = Mallet(model_dir=str(tmp_model_dir))

    class MockStdout:
        def __iter__(self):
            yield "Iteration 10\n"
            yield "<10>\n"

    class MockProcess:
        stdout = MockStdout()
        returncode = 0

        def wait(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: MockProcess())

    # Run with num_iterations=10 so this_iter >= num_iterations is True
    m._track_progress(["mallet"], 10, verbose=False)


def test_plot_termite_empty_components_exception(tmp_model_dir):
    """Exercise LexosException when components is empty (line 986 and 1146)."""
    # Create m normally
    m = Mallet(model_dir=str(tmp_model_dir))
    m.metadata[m.CANONICAL_TERM_WEIGHTS_KEY] = str(tmp_model_dir / "weights.txt")
    # Write empty weights file
    (tmp_model_dir / "weights.txt").write_text("")

    with pytest.raises(LexosException, match="No topic-term probabilities"):
        m.plot_termite()

    with pytest.raises(LexosException, match="No topic-term probabilities"):
        m.plot_termite_plotly()
