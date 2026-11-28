"""The built-in store: records written step by step and read back exactly; collections."""

import gzip
import itertools
import json
import re
from pathlib import Path
from typing import Any, ClassVar

import pytest

from ssapling.core import UnknownComponentError
from ssapling.data import (
    Collections,
    JsonCodec,
    Provenance,
    Record,
    RecordBuilder,
    RecordHeader,
    RecordStep,
    RecordStore,
    RecordSummary,
    Store,
    StoreError,
    UniformSampler,
    UnknownDocumentError,
    UnknownRecordError,
    codecs,
    samplers,
)
from ssapling.environments import ResetResult, StepResult
from ssapling.teachers import TeacherRequest, TeacherResponse
from tests.fixtures.collators import BlobCodec, register_components
from tests.fixtures.environments import DigitPadEnv, NimEnv
from tests.fixtures.tasks import AdditionSettings, AdditionTask, NumberBook, PuzzleBook
from tests.fixtures.teachers import DigitTutor, DigitTutorSettings


def digit_pad_record(record_id: str = "pad-1") -> Record:
    """A record with a teacher in the environment, provenance, seeds, and tagged payloads."""
    env = DigitPadEnv(teacher=DigitTutor(DigitTutorSettings(intervene=True), task=AdditionTask()))
    builder = RecordBuilder(
        RecordHeader(
            id=record_id,
            instance_id="add-45-57",
            participants=("student",),
            reset=env.reset(options={"a": 45, "b": 57}),
            provenance=Provenance(source="addition", params={"digits": 2}, seed=41),
            seeds={"reset": 7},
            clock="simulated",
            teacher_placement="environment",
            metadata={"shape": (2, 3), "raw": b"\x00\x01"},
        )
    )
    for index, digit in enumerate("301"):
        result = env.step({"student": digit})
        builder.append(
            RecordStep(
                index=index,
                acting=("student",),
                proposals={"student": digit},
                executed_actions=result.executed_actions,
                teacher_responses=result.teacher_responses or (),
                transition=result,
            )
        )
    return builder.finish(RecordSummary.terminated(metadata={"steps": 3}))


def nim_record() -> Record:
    env = NimEnv(stones=5)
    builder = RecordBuilder(
        RecordHeader(id="nim-1", instance_id="nim", participants=NimEnv.agents, reset=env.reset())
    )
    for index, take in enumerate((2, 2, 1)):
        (player,) = env.next_agents
        builder.append(
            RecordStep(
                index=index,
                acting=(player,),
                proposals={player: take},
                transition=env.step({player: take}),
            )
        )
    return builder.finish(RecordSummary.terminated())


def static_record() -> Record:
    builder = RecordBuilder(RecordHeader(id="static-1", instance_id="p1", participants=("solver",)))
    builder.append(
        RecordStep(
            index=0,
            acting=("solver",),
            presented={"solver": [[1, 0]]},
            predictions={"solver": [[0, 1]]},
        )
    )
    return builder.record  # unfinished


# The store's directory


def test_a_new_store_writes_its_manifest(tmp_path: Path):
    RecordStore(tmp_path / "store")
    manifest = json.loads((tmp_path / "store" / "manifest.json").read_text())
    assert manifest == {"format": "ssapling-store", "version": 1}
    RecordStore(tmp_path / "store")  # and opens again


def test_a_directory_that_is_not_a_store_is_refused(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(StoreError, match="not empty and has no SSAPling manifest"):
        RecordStore(tmp_path)


def test_a_store_from_a_newer_ssapling_is_refused(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "ssapling-store", "version": 3}))
    with pytest.raises(StoreError, match=r"version 3.*upgrade SSAPling"):
        RecordStore(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(StoreError, match="not an SSAPling store manifest"):
        RecordStore(tmp_path)


def test_an_unknown_codec_is_refused_when_the_store_is_opened(tmp_path: Path):
    with pytest.raises(UnknownComponentError, match="Unknown codec 'msgpack'"):
        RecordStore(tmp_path, codec="msgpack")


def test_the_built_in_store_is_a_store(tmp_path: Path):
    store: Store = RecordStore(tmp_path)  # checked by the type checker
    assert store.record_ids() == ()


# Records


@pytest.mark.parametrize("make", [digit_pad_record, nim_record, static_record])
def test_a_record_comes_back_exactly(tmp_path: Path, make):
    record = make()
    store = RecordStore(tmp_path)
    store.write(record)
    assert store.read(record.header.id) == record


def test_tuples_and_bytes_in_payloads_survive(tmp_path: Path):
    store = RecordStore(tmp_path)
    store.write(digit_pad_record())
    metadata = store.read("pad-1").header.metadata
    assert metadata == {"shape": (2, 3), "raw": b"\x00\x01"}


def test_a_record_is_written_step_by_step_and_readable_before_it_is_finished(tmp_path: Path):
    record = digit_pad_record()
    store = RecordStore(tmp_path)
    store.begin(record.header)
    store.append("pad-1", record.steps[0])
    so_far = store.read("pad-1")
    assert so_far.steps == record.steps[:1]
    assert not so_far.finished
    for step in record.steps[1:]:
        store.append("pad-1", step)
    store.finish("pad-1", record.summary)  # type: ignore[arg-type]
    assert store.read("pad-1") == record


def test_every_line_is_json_and_the_file_names_its_codec(tmp_path: Path):
    store = RecordStore(tmp_path)
    store.write(digit_pad_record())
    lines = (tmp_path / "records" / "pad-1.jsonl").read_text().splitlines()
    documents = [json.loads(line) for line in lines]
    assert [doc["kind"] for doc in documents] == ["header", "step", "step", "step", "summary"]
    assert documents[0]["codec"] == "json"


def test_a_partly_written_last_line_is_ignored(tmp_path: Path):
    record = digit_pad_record()
    store = RecordStore(tmp_path)
    store.begin(record.header)
    store.append("pad-1", record.steps[0])
    with (tmp_path / "records" / "pad-1.jsonl").open("ab") as file:
        file.write(b'{"kind":"step","ind')  # the run stopped mid-write
    assert store.read("pad-1").steps == record.steps[:1]


def test_a_damaged_line_is_reported_with_its_file_and_line(tmp_path: Path):
    store = RecordStore(tmp_path)
    store.write(digit_pad_record())
    path = tmp_path / "records" / "pad-1.jsonl"
    lines = path.read_bytes().split(b"\n")
    lines[2] = b"{not json"
    path.write_bytes(b"\n".join(lines))
    with pytest.raises(StoreError, match=r"pad-1\.jsonl, line 3: not valid JSON"):
        store.read("pad-1")


def lines_changed(change):
    """A damage: ``change`` applied to a file's lines, each read as JSON."""

    def damage(text: str) -> str:
        lines = [json.loads(line) for line in text.splitlines()]
        return "".join(json.dumps(line) + "\n" for line in change(lines))

    return damage


DAMAGES = {
    "record without a header": (
        "records/pad-1.jsonl",
        lines_changed(lambda ls: [{**ls[0], "kind": "step"}, *ls[1:]]),
        "the first line is not a record header",
    ),
    "record going on after its summary": (
        "records/pad-1.jsonl",
        lines_changed(lambda ls: [*ls, ls[1]]),
        "a line follows the summary",
    ),
    "record with an unknown line": (
        "records/pad-1.jsonl",
        lines_changed(lambda ls: [ls[0], {**ls[1], "kind": "note"}, *ls[2:]]),
        "unknown kind of line 'note'",
    ),
    "record naming no codec": (
        "records/pad-1.jsonl",
        lines_changed(lambda ls: [{k: v for k, v in ls[0].items() if k != "codec"}, *ls[1:]]),
        "the first line does not name a codec",
    ),
    "collection without a header": (
        "collections/validation.jsonl",
        lines_changed(lambda ls: [{**ls[0], "kind": "record"}, *ls[1:]]),
        "the first line is not a collection header",
    ),
    "document with an extra line": (
        "documents/run.jsonl",
        lines_changed(lambda ls: [*ls, ls[1]]),
        "not a document file",
    ),
    "document without its body": (
        "documents/run.jsonl",
        lines_changed(lambda ls: [ls[0], {"other": 1}]),
        "not a document file",
    ),
    "document whose body is not a mapping": (
        "documents/run.jsonl",
        lines_changed(lambda ls: [ls[0], [1]]),
        "not a document file",
    ),
    "manifest that is not JSON": (
        "manifest.json",
        lambda text: "{not json",
        "not valid JSON",
    ),
}

READS = {  # what reads each damaged file, by the folder it is in
    "records": lambda root, book: RecordStore(root).read("pad-1"),
    "collections": lambda root, book: RecordStore(root).load_collections(book),
    "documents": lambda root, book: RecordStore(root).load_document("run"),
    "manifest.json": lambda root, book: RecordStore(root),
}


@pytest.mark.parametrize("damage", DAMAGES.values(), ids=DAMAGES.keys())
def test_a_damaged_store_file_is_reported_never_misread(tmp_path: Path, damage):
    file, change, message = damage
    store = RecordStore(tmp_path)
    store.write(digit_pad_record())
    book = NumberBook()
    collections = Collections(book)
    collections.build("validation", sampler=UniformSampler(source=book), size=2, seed=1)
    store.save_collection(collections, "validation")
    store.save_document("run", {"seed": 7})
    path = tmp_path / file
    path.write_text(change(path.read_text()))

    with pytest.raises(StoreError, match=message):
        READS[file.split("/")[0]](tmp_path, book)


def test_steps_are_checked_and_a_bad_one_is_not_written(tmp_path: Path):
    record = digit_pad_record()
    store = RecordStore(tmp_path)
    store.begin(record.header)
    path = tmp_path / "records" / "pad-1.jsonl"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="step index 1 is out of order"):
        store.append("pad-1", record.steps[1])
    with pytest.raises(TypeError, match="the json codec cannot encode set"):
        store.append("pad-1", RecordStep(index=0, acting=("student",), proposals={"student": {1}}))
    assert path.read_bytes() == before


def test_a_header_that_cannot_be_encoded_creates_no_record(tmp_path: Path):
    header = RecordHeader(id="ep-1", instance_id="i", participants=("a",), metadata={"bad": {1, 2}})
    store = RecordStore(tmp_path)
    with pytest.raises(TypeError, match=r"metadata\.bad"):
        store.begin(header)
    assert store.record_ids() == ()


def test_record_ids_round_trip_through_file_names(tmp_path: Path):
    store = RecordStore(tmp_path)
    for record_id in ("run/1:a", "épisode 2", "..", "CON-3"):
        store.write(Record(header=RecordHeader(id=record_id, instance_id="i", participants=("a",))))
    assert store.record_ids() == ("..", "CON-3", "run/1:a", "épisode 2")
    assert store.read("run/1:a").header.id == "run/1:a"


def test_a_record_id_is_used_once(tmp_path: Path):
    store = RecordStore(tmp_path)
    store.write(digit_pad_record())
    with pytest.raises(ValueError, match="already holds a record 'pad-1'"):
        store.begin(digit_pad_record().header)


def test_unknown_records_are_reported(tmp_path: Path):
    store = RecordStore(tmp_path)
    with pytest.raises(UnknownRecordError, match="holds no record 'ep-9'"):
        store.read("ep-9")
    with pytest.raises(UnknownRecordError):
        store.append("ep-9", RecordStep(index=0, acting=()))
    with pytest.raises(ValueError, match="a record id must be a non-empty string"):
        store.read("")


def test_only_the_store_that_began_a_record_writes_to_it(tmp_path: Path):
    record = digit_pad_record()
    first = RecordStore(tmp_path)
    first.begin(record.header)
    first.append("pad-1", record.steps[0])

    later = RecordStore(tmp_path)  # after a restart, say
    with pytest.raises(ValueError, match="'pad-1' takes no more steps here"):
        later.append("pad-1", record.steps[1])
    with pytest.raises(ValueError, match="'pad-1' takes no more steps here"):
        later.finish("pad-1", RecordSummary.truncated())
    assert later.read("pad-1").steps == record.steps[:1]  # unfinished, as it was written

    with pytest.raises(ValueError, match="step index 2 is out of order: the next step is 1"):
        first.append("pad-1", record.steps[2])
    for step in record.steps[1:]:
        first.append("pad-1", step)
    first.finish("pad-1", RecordSummary.terminated(metadata={"steps": 3}))
    assert later.read("pad-1") == record
    with pytest.raises(ValueError, match="'pad-1' takes no more steps here"):
        first.finish("pad-1", RecordSummary.truncated())


def test_documents_are_saved_whole_and_never_overwritten(tmp_path: Path):
    store = RecordStore(tmp_path)
    document = {"aggregates": {"accuracy": 0.75}, "pair": (1, 2), "raw": b"\x00"}
    store.save_document("results/assess-1", document)
    assert RecordStore(tmp_path).load_document("results/assess-1") == document
    with pytest.raises(ValueError, match="already holds a document 'results/assess-1'"):
        store.save_document("results/assess-1", {})
    with pytest.raises(UnknownDocumentError, match="holds no document 'nothing'"):
        store.load_document("nothing")


def test_the_store_lists_its_documents(tmp_path: Path):
    store = RecordStore(tmp_path)
    assert store.document_names() == ()
    for name in ("run", "checkpoints/12", "resume-1/checkpoints/15"):
        store.save_document(name, {})
    assert store.document_names() == ("checkpoints/12", "resume-1/checkpoints/15", "run")


def test_each_file_is_read_with_the_codec_it_names(tmp_path: Path):
    register_components()  # registers the "sets" codec
    header = RecordHeader(
        id="ep-1", instance_id="i", participants=("a",), metadata={"tags": {"x", "y"}}
    )
    RecordStore(tmp_path, codec="sets").write(Record(header=header))
    assert RecordStore(tmp_path).read("ep-1").header.metadata == {
        "tags": {"x", "y"}
    }  # json by default


def test_a_record_from_a_newer_ssapling_is_refused_with_its_file(tmp_path: Path):
    store = RecordStore(tmp_path)
    store.write(nim_record())
    path = tmp_path / "records" / "nim-1.jsonl"
    path.write_text(path.read_text().replace('"schema_version":1', '"schema_version":2'))
    with pytest.raises(ValueError, match="schema version 2") as caught:
        store.read("nim-1")
    assert any("nim-1.jsonl" in note for note in caught.value.__notes__)


def test_responses_of_every_status_come_back(tmp_path: Path):
    request = TeacherRequest(id="r", operation="review_action")
    answer = TeacherResponse.answered(
        request, {"feedback": {"a": ("note", 1)}}, detail={"cost": 0.1}
    )
    responses = [
        answer,
        answer.as_stale(),
        TeacherResponse.failed(request, "boom"),
        TeacherResponse.abstained(request),
    ]
    header = RecordHeader(
        id="ep-1",
        instance_id="i",
        participants=("a",),
        reset=ResetResult(observations={"a": 0}),
        teacher_placement="coordinator",
    )
    step = RecordStep(
        index=0,
        acting=("a",),
        teacher_responses=responses,
        transition=StepResult(observations={"a": 1}),
    )
    store = RecordStore(tmp_path)
    store.write(Record(header=header, steps=(step,)))
    assert store.read("ep-1").steps[0].teacher_responses == tuple(responses)


# Collections


def test_collections_are_saved_and_loaded_with_their_reservations(tmp_path: Path):
    book = NumberBook()
    collections = Collections(book, source_name="number_book")
    uniform = UniformSampler(source=book)
    validation = collections.build("validation", sampler=uniform, size=5, seed=1)
    test = collections.build("test", sampler=uniform, size=5, seed=2, held_out=True)
    store = RecordStore(tmp_path)
    store.save_collection(collections, "validation")
    store.save_collection(collections, "test")

    loaded = store.load_collections(book, source_name="number_book")
    assert loaded.names() == ("validation", "test")
    assert loaded.get("validation") == validation
    assert loaded.held_out("test")
    assert loaded.get("test", purpose="evaluation") == test

    reserved = {d.instance.problem_key for d in validation + test}
    training = list(
        itertools.islice(loaded.remainder(sampler=UniformSampler(source=book), seed=3), 100)
    )
    assert reserved.isdisjoint(d.instance.problem_key for d in training)
    more = loaded.build("more", sampler=UniformSampler(source=book), size=5, seed=4)
    assert reserved.isdisjoint(d.instance.problem_key for d in more)


def test_generated_instances_and_tuple_keys_survive_saving(tmp_path: Path):
    task = AdditionTask(AdditionSettings(max_digits=3))
    sampler = samplers.create("generated", {"vary": "digits", "values": [1, 2, 3]}, source=task)
    collections = Collections(task, source_name="addition")
    validation = collections.build("validation", sampler=sampler, size=20, seed=1)
    store = RecordStore(tmp_path)
    store.save_collection(collections, "validation")
    loaded = store.load_collections(task).get("validation")
    assert loaded == validation
    assert isinstance(loaded[0].instance.equivalence_key, tuple)


def test_a_collection_is_saved_once(tmp_path: Path):
    book = PuzzleBook()
    collections = Collections(book)
    collections.build("v", sampler=UniformSampler(source=book), size=1, seed=1)
    store = RecordStore(tmp_path)
    store.save_collection(collections, "v")
    with pytest.raises(ValueError, match="already holds a collection 'v'"):
        store.save_collection(collections, "v")


def test_loading_from_an_empty_store_gives_no_collections(tmp_path: Path):
    assert RecordStore(tmp_path).load_collections(NumberBook()).names() == ()


# Compressed records


def test_a_finished_record_is_compressed_and_reads_back_unchanged(tmp_path: Path):
    """Given a store with compress=True, when a record is written whole, then its file is gzip,
    named for the record with .jsonl.gz, and it reads back unchanged, through any store."""
    record = digit_pad_record()
    RecordStore(tmp_path, compress=True).write(record)
    (path,) = (tmp_path / "records").iterdir()
    assert path.name == "pad-1.jsonl.gz"
    assert gzip.decompress(path.read_bytes()).startswith(b'{"kind":"header"')
    assert RecordStore(tmp_path, compress=True).read("pad-1") == record
    assert RecordStore(tmp_path).read("pad-1") == record


def test_an_unfinished_record_stays_plain_and_readable(tmp_path: Path):
    """Given a store with compress=True, when a record is begun and given two steps but not
    finished, then its file is plain, as without compression, and reads back with those steps:
    an interrupted run loses nothing."""
    record = digit_pad_record()
    store = RecordStore(tmp_path, compress=True)
    store.begin(record.header)
    for step in record.steps[:2]:
        store.append(record.header.id, step)
    assert [p.name for p in (tmp_path / "records").iterdir()] == ["pad-1.jsonl"]
    read = store.read("pad-1")
    assert read.steps == record.steps[:2]
    assert read.summary is None


def test_plain_and_compressed_records_read_alike(tmp_path: Path):
    """Given one store holding a record written without compression and one written with it, then
    both read back, and record_ids lists each once."""
    plain, packed = digit_pad_record("plain"), digit_pad_record("packed")
    RecordStore(tmp_path).write(plain)
    RecordStore(tmp_path, compress=True).write(packed)
    store = RecordStore(tmp_path)
    assert store.record_ids() == ("packed", "plain")
    assert (store.read("plain"), store.read("packed")) == (plain, packed)


def test_a_compressed_record_id_is_used_once(tmp_path: Path):
    """Given a compressed record, when another record with its id is begun, then it is refused,
    by a store with compression or without."""
    RecordStore(tmp_path, compress=True).write(digit_pad_record())
    for compress in (True, False):
        with pytest.raises(ValueError, match="already holds a record 'pad-1'"):
            RecordStore(tmp_path, compress=compress).begin(digit_pad_record().header)


def test_a_compressed_record_has_the_same_bytes_each_time(tmp_path: Path):
    """Given the same record written compressed into two stores, then the two files are byte for
    byte the same: no time is stored in the gzip header."""
    for name in ("one", "two"):
        RecordStore(tmp_path / name, compress=True).write(digit_pad_record())
    one, two = ((tmp_path / n / "records" / "pad-1.jsonl.gz").read_bytes() for n in ("one", "two"))
    assert one == two


# Documents with binary parts

CHECKPOINT = {"step": 12, "weights": b"\x00\x01\x02\xff", "layers": [{"bias": b"\x07"}], "at": (1,)}
BLOB = b"\x00\x01\x02\xff\x07"  # what the "blobs" codec makes of it: every bytes value, in one part

V1_DOCUMENT = {"aggregates": {"accuracy": 0.75}, "pair": (1, 2), "raw": b"\x00"}
V1_FILE = (  # documents/results%2Fassess-1.jsonl, as SSAPling 0.1.0 wrote V1_DOCUMENT
    b'{"kind":"document","codec":"json","name":"results/assess-1"}\n'
    b'{"document":{"aggregates":{"accuracy":0.75},"pair":{"__tuple__":[1,2]},'
    b'"raw":{"__bytes__":"AA=="}}}\n'
)


def blob_store(root: Path) -> RecordStore:
    register_components()  # registers the "blobs" codec
    return RecordStore(root, codec="blobs")


def header_and_parts(root: Path, file_name: str) -> tuple[dict[str, Any], list[Path]]:
    """A saved document's header line, and the files in its parts directory."""
    path = root / "documents" / f"{file_name}.jsonl"
    directory = path.with_suffix(".parts")
    parts = sorted(directory.iterdir()) if directory.exists() else []
    return json.loads(path.read_text().splitlines()[0]), parts


def version(root: Path) -> int:
    number: int = json.loads((root / "manifest.json").read_text())["version"]
    return number


def files(root: Path) -> dict[str, bytes]:
    """Every file under ``root``, by name, with its bytes."""
    return {path.name: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_a_documents_parts_are_raw_bytes_in_files_of_their_own(tmp_path: Path):
    """Given a codec with encode_document, when a document is saved, then each part it returns is
    a file of raw bytes, the header line names that file and its size, and no base64 is written.
    The document reads back equal, through a store opened with any codec."""
    blob_store(tmp_path).save_document("checkpoints/12", CHECKPOINT)
    header, (part,) = header_and_parts(tmp_path, "checkpoints%2F12")
    assert re.fullmatch(r"0-[0-9a-f]{8}\.bin", part.name)
    assert part.read_bytes() == BLOB
    assert header == {
        "kind": "document",
        "codec": "blobs",
        "name": "checkpoints/12",
        "parts": [{"file": part.name, "size": len(BLOB)}],
    }
    assert "__bytes__" not in (tmp_path / "documents" / "checkpoints%2F12.jsonl").read_text()
    assert RecordStore(tmp_path).load_document("checkpoints/12") == CHECKPOINT


def test_a_document_that_yields_no_parts_has_no_parts_directory(tmp_path: Path):
    """Given a codec with encode_document that returns no parts for a document, then the header
    says so with an empty list, no directory is made, and the document reads back equal."""
    store = blob_store(tmp_path)
    store.save_document("run", {"seed": 7, "at": (1, 2)})
    header, parts = header_and_parts(tmp_path, "run")
    assert header["parts"] == []
    assert parts == []
    assert [path.name for path in (tmp_path / "documents").iterdir()] == ["run.jsonl"]
    assert store.load_document("run") == {"seed": 7, "at": (1, 2)}


def test_a_store_is_version_2_once_a_document_is_written_with_encode_document(tmp_path: Path):
    """Given a version 1 store, when records, collections and a json document are written, then
    it stays version 1, which SSAPling 0.1.0 reads. When a document is first written through
    encode_document, then it becomes version 2, and it opens and reads as before."""
    store = blob_store(tmp_path)
    store.write(digit_pad_record())
    RecordStore(tmp_path).save_document("run", {"seed": 7})
    assert version(tmp_path) == 1

    store.save_document("checkpoints/12", CHECKPOINT)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {
        "format": "ssapling-store",
        "version": 2,
    }
    reopened = RecordStore(tmp_path)
    assert reopened.load_document("run") == {"seed": 7}
    assert reopened.read("pad-1") == digit_pad_record()


def test_a_document_with_parts_is_never_overwritten(tmp_path: Path):
    """Given a saved document with parts, when its name is saved again, then the save is refused
    and the first document's files are as they were."""
    store = blob_store(tmp_path)
    store.save_document("checkpoints/12", CHECKPOINT)
    before = files(tmp_path)
    assert len(before) == 3  # the manifest, the document's lines, and its part
    with pytest.raises(ValueError, match="already holds a document 'checkpoints/12'"):
        store.save_document("checkpoints/12", {"weights": b"other"})
    assert files(tmp_path) == before
    assert store.load_document("checkpoints/12") == CHECKPOINT


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        ({"seed": 7}, "encode_document must return a pair"),
        (({"seed": 7}, b"\x00"), "the parts must be a list or a tuple"),
        (({"seed": 7}, [b"\x00", "text"]), "part 1 must be bytes, a bytearray or a memoryview"),
        (({"seed": 7}, [memoryview(b"\x00\x01\x02")[::2]]), "part 0 must be a contiguous"),
        (({"tags": {1, 2}}, [b"\x00"]), "not JSON serializable"),
    ],
    ids=[
        "not a pair",
        "parts that are not a list",
        "a part that is text",
        "a part with gaps",
        "a value JSON cannot hold",
    ],
)
def test_a_wrong_return_from_encode_document_writes_nothing(
    tmp_path: Path, returned: Any, message: str
):
    """Given a codec whose encode_document returns something the store cannot write, when a
    document is saved, then a TypeError says what, and nothing is written: no part, no document,
    no new version."""
    wrong = type("Wrong", (BlobCodec,), {"encode_document": lambda self, document: returned})
    codecs.register("wrong", wrong, replace=True)
    store = RecordStore(tmp_path, codec="wrong")
    with pytest.raises(TypeError, match=message):
        store.save_document("checkpoints/12", CHECKPOINT)
    assert not (tmp_path / "documents").exists()
    assert store.document_names() == ()
    assert version(tmp_path) == 1


def test_a_save_interrupted_while_writing_parts_leaves_no_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Given a save that stops after a part's bytes are written, before its document line, then
    the store holds no such document: it is not listed and not found. The store is version 2
    already, and the part it left is never read: saving the name again writes new files, and the
    document reads back whole.

    The save is stopped where the store flushes the part to the disk, its second flush after the
    manifest's, so this also checks that each is flushed, and in that order."""
    flushed = []

    def cut(descriptor: int) -> None:
        flushed.append(descriptor)
        if len(flushed) == 2:
            raise OSError("the power went")

    store = blob_store(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr("ssapling.data.storage.os.fsync", cut)
        with pytest.raises(OSError, match="the power went"):
            store.save_document("checkpoints/12", CHECKPOINT)
    assert version(tmp_path) == 2  # stamped before any part, so 0.1.0 never opens this store
    directory = tmp_path / "documents" / "checkpoints%2F12.parts"
    (orphan,) = directory.iterdir()  # written before the line, which never was
    assert not (tmp_path / "documents" / "checkpoints%2F12.jsonl").exists()
    assert store.document_names() == ()
    with pytest.raises(UnknownDocumentError):
        store.load_document("checkpoints/12")

    store.save_document("checkpoints/12", CHECKPOINT)
    header, parts = header_and_parts(tmp_path, "checkpoints%2F12")
    assert len(parts) == 2
    assert header["parts"][0]["file"] != orphan.name
    assert store.document_names() == ("checkpoints/12",)
    assert store.load_document("checkpoints/12") == CHECKPOINT


@pytest.mark.parametrize(("has", "lacks"), [("encode", "decode"), ("decode", "encode")])
def test_a_codec_with_half_the_document_methods_is_refused(tmp_path: Path, has: str, lacks: str):
    """Given a codec with only one of encode_document and decode_document, when a store is opened
    with it, then a TypeError names the one it lacks."""
    half = type("Half", (JsonCodec,), {f"{has}_document": getattr(BlobCodec, f"{has}_document")})
    codecs.register("half", half, replace=True)
    with pytest.raises(TypeError, match=f"'half' has {has}_document but no {lacks}_document"):
        RecordStore(tmp_path, codec="half")


PART_DAMAGES = {
    "missing": (lambda part: part.unlink(), "is missing"),
    "cut short": (lambda part: part.write_bytes(BLOB[:2]), "is 2 bytes, but its document says 5"),
    "too long": (lambda part: part.write_bytes(BLOB + b"!"), "is 6 bytes, but its document says 5"),
}


@pytest.mark.parametrize("damage", PART_DAMAGES.values(), ids=PART_DAMAGES.keys())
def test_a_missing_or_wrong_sized_part_is_reported_never_misread(tmp_path: Path, damage):
    """Given a document whose part file is missing or not the size its header says, when it is
    loaded, then a StoreError names the file and what is wrong."""
    change, message = damage
    store = blob_store(tmp_path)
    store.save_document("checkpoints/12", CHECKPOINT)
    _, (part,) = header_and_parts(tmp_path, "checkpoints%2F12")
    change(part)
    with pytest.raises(StoreError, match=rf"{re.escape(part.name)}: the part {message}"):
        store.load_document("checkpoints/12")


@pytest.mark.parametrize(
    "listed",
    ["0-00000000.bin", [{"size": 5}], [{"file": "../run.jsonl", "size": 5}]],
    ids=["not a list", "no file name", "a file outside the parts directory"],
)
def test_a_header_that_does_not_list_its_parts_is_reported(tmp_path: Path, listed: Any):
    """Given a document whose header's parts are not a list of part files and sizes, when it is
    loaded, then a StoreError says so, and no file outside its parts directory is read."""
    store = blob_store(tmp_path)
    store.save_document("checkpoints/12", CHECKPOINT)
    path = tmp_path / "documents" / "checkpoints%2F12.jsonl"
    header, document = path.read_text().splitlines()
    path.write_text(json.dumps({**json.loads(header), "parts": listed}) + "\n" + document + "\n")
    with pytest.raises(StoreError, match="the header does not list the document's parts"):
        store.load_document("checkpoints/12")


@pytest.mark.parametrize("body", ['{"other":1}', "[1]"], ids=["no document", "not a mapping"])
def test_a_document_with_parts_and_a_damaged_body_is_reported(tmp_path: Path, body: str):
    """Given a document with parts whose second line is not its body, when it is loaded, then a
    StoreError says it is not a document file."""
    store = blob_store(tmp_path)
    store.save_document("checkpoints/12", CHECKPOINT)
    path = tmp_path / "documents" / "checkpoints%2F12.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n" + body + "\n")
    with pytest.raises(StoreError, match="not a document file"):
        store.load_document("checkpoints/12")


MANIFEST_DAMAGES = {
    "not JSON": (lambda manifest: manifest.write_text("{not json"), "not valid JSON"),
    "missing": (lambda manifest: manifest.unlink(), "the store's manifest is missing"),
    "another format": (
        lambda manifest: manifest.write_text('{"format": "other", "version": 1}'),
        "not an SSAPling store manifest",
    ),
    "no version": (
        lambda manifest: manifest.write_text('{"format": "ssapling-store"}'),
        "has version None",
    ),
}


@pytest.mark.parametrize("damage", MANIFEST_DAMAGES.values(), ids=MANIFEST_DAMAGES.keys())
def test_a_manifest_damaged_after_the_store_is_opened_is_reported(tmp_path: Path, damage):
    """Given an open store whose manifest is then damaged or removed, when a document is saved
    with parts, which reads the manifest to make the store version 2, then a StoreError says
    what is wrong with it, as when a store is opened, and no part or document is written."""
    change, message = damage
    store = blob_store(tmp_path)
    change(tmp_path / "manifest.json")
    with pytest.raises(StoreError, match=message):
        store.save_document("checkpoints/12", CHECKPOINT)
    assert not (tmp_path / "documents").exists()


def test_parts_are_refused_by_a_codec_that_cannot_decode_them(tmp_path: Path):
    """Given a document with parts, when its codec's name now gives a codec without
    decode_document, then loading raises StoreError and does not misread the document."""
    codecs.register("changed", BlobCodec, replace=True)
    RecordStore(tmp_path, codec="changed").save_document("checkpoints/12", CHECKPOINT)
    codecs.register("changed", JsonCodec, replace=True)
    with pytest.raises(StoreError, match="the codec 'changed' has no decode_document"):
        RecordStore(tmp_path).load_document("checkpoints/12")


def test_the_json_codec_writes_a_document_as_0_1_0_did(tmp_path: Path):
    """Given a codec without the document methods, when a document is saved, then its file is
    byte for byte what SSAPling 0.1.0 wrote, and the store stays version 1."""
    RecordStore(tmp_path).save_document("results/assess-1", V1_DOCUMENT)
    documents = tmp_path / "documents"
    assert [path.name for path in documents.iterdir()] == ["results%2Fassess-1.jsonl"]
    assert (documents / "results%2Fassess-1.jsonl").read_bytes() == V1_FILE
    assert version(tmp_path) == 1


@pytest.mark.parametrize("codec", ["json", "blobs"])
def test_a_document_written_by_0_1_0_reads_back_exactly(tmp_path: Path, codec: str):
    """Given a store as SSAPling 0.1.0 wrote it, when its document is loaded, by a store whose
    own codec has the document methods or not, then it comes back exactly, read with the codec
    its file names, and the store is left as it was."""
    register_components()
    (tmp_path / "documents").mkdir()
    (tmp_path / "manifest.json").write_text('{"format": "ssapling-store", "version": 1}\n')
    (tmp_path / "documents" / "results%2Fassess-1.jsonl").write_bytes(V1_FILE)
    store = RecordStore(tmp_path, codec=codec)
    assert store.document_names() == ("results/assess-1",)
    assert store.load_document("results/assess-1") == V1_DOCUMENT
    assert version(tmp_path) == 1


def test_a_document_without_parts_in_its_header_is_read_with_decode(tmp_path: Path):
    """Given a document saved by the json codec under a name that now gives a codec with the
    document methods, then it is still read with decode: its header lists no parts."""

    def refuse(self: Any, value: Any, parts: Any) -> Any:
        raise AssertionError("decode_document was called for a document without parts")

    codecs.register("grown", JsonCodec, replace=True)
    RecordStore(tmp_path, codec="grown").save_document("run", {"raw": b"\x00", "at": (1,)})
    codecs.register("grown", type("Grown", (BlobCodec,), {"decode_document": refuse}), replace=True)
    assert RecordStore(tmp_path).load_document("run") == {"raw": b"\x00", "at": (1,)}


class ThreeParts(BlobCodec):
    """Keeps a document's "parts" as its parts, and counts its calls."""

    calls: ClassVar[list[Any]] = []

    def encode_document(self, document: Any) -> tuple[Any, list[Any]]:
        self.calls.append("encode_document")
        return {"count": len(document["parts"])}, list(document["parts"])

    def decode_document(self, value: Any, parts: Any) -> Any:
        self.calls.append(("decode_document", value, parts))
        return {"parts": parts}


def test_several_parts_of_any_bytes_type_come_back_as_bytes_in_order(tmp_path: Path):
    """Given an encode_document that returns bytes, a bytearray, a memoryview of wider items and
    an empty part, when the document is saved and loaded, then encode_document is called once,
    each part is a file named by its index with its size in bytes, and decode_document is called
    once with the value and every part as bytes, in the order they were returned."""
    codecs.register("three", ThreeParts, replace=True)
    ThreeParts.calls.clear()
    wide = memoryview(b"\x01\x00\x02\x00").cast("H")  # two items, four bytes
    store = RecordStore(tmp_path, codec="three")
    store.save_document("run", {"parts": [b"a", bytearray(b"bb"), wide, b""]})
    assert ThreeParts.calls == ["encode_document"]

    header, parts = header_and_parts(tmp_path, "run")
    assert [re.sub(r"-[0-9a-f]{8}", "", part.name) for part in parts] == [
        f"{n}.bin" for n in "0123"
    ]
    assert [entry["file"] for entry in header["parts"]] == [part.name for part in parts]
    assert [entry["size"] for entry in header["parts"]] == [1, 2, 4, 0]

    expected = [b"a", b"bb", b"\x01\x00\x02\x00", b""]
    assert store.load_document("run") == {"parts": expected}
    assert ThreeParts.calls[1:] == [("decode_document", {"count": 4}, expected)]
    assert all(type(part) is bytes for part in ThreeParts.calls[1][2])


def test_documents_are_listed_alike_with_parts_or_without(tmp_path: Path):
    """Given plain documents, documents with parts, and a parts directory left by an interrupted
    save, then document_names lists each document once and nothing else."""
    RecordStore(tmp_path).save_document("run", {"seed": 7})
    store = blob_store(tmp_path)
    store.save_document("checkpoints/12", CHECKPOINT)
    store.save_document("resumes/1", {"checkpoint": None})
    orphan = tmp_path / "documents" / "checkpoints%2F20.parts"
    orphan.mkdir()
    (orphan / "0-00000000.bin").write_bytes(BLOB)
    assert store.document_names() == ("checkpoints/12", "resumes/1", "run")
    assert RecordStore(tmp_path).document_names() == store.document_names()


def test_records_and_collections_have_no_parts(tmp_path: Path):
    """Given a codec with the document methods, when a record and a collection are written, then
    they are encoded with encode, bytes inline, in one file each, and the store stays version 1."""
    store = blob_store(tmp_path)
    record = digit_pad_record()  # its header's metadata holds bytes
    store.write(record)
    book = NumberBook()
    collections = Collections(book)
    saved = collections.build("validation", sampler=UniformSampler(source=book), size=2, seed=1)
    store.save_collection(collections, "validation")

    assert store.read("pad-1") == record
    assert store.load_collections(book).get("validation") == saved
    assert '"__bytes__"' in (tmp_path / "records" / "pad-1.jsonl").read_text()
    assert sorted(files(tmp_path)) == ["manifest.json", "pad-1.jsonl", "validation.jsonl"]
    assert version(tmp_path) == 1


def test_any_document_name_is_safe_with_parts(tmp_path: Path):
    """Given document names with characters a file name cannot hold, when each is saved with a
    part, then each reads back, under its own name."""
    store = blob_store(tmp_path)
    names = ("run/1:a", "épisode 2", "..", "CON", "a.parts")
    for name in names:
        store.save_document(name, {"name": name, "weights": name.encode()})
    assert store.document_names() == tuple(sorted(names))
    for name in names:
        assert store.load_document(name) == {"name": name, "weights": name.encode()}
