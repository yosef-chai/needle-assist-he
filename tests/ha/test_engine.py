"""The plumbing between Home Assistant and a native library.

No real engine is loaded anywhere here: the native library, the download and
the ctypes call are all replaced. What is under test is the code around them -
which weights get chosen, which tools get declared, and what happens when the
engine returns something broken, which on Hebrew it does.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import struct
import sys
import zipfile
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from custom_components.needle_assist import engine_lib, needle_compat
from custom_components.needle_assist.const import BUNDLED_WEIGHTS
from custom_components.needle_assist.needle_runner import NeedleRunner

RUNNER = "custom_components.needle_assist.needle_runner"
PACKAGE = "custom_components.needle_assist"


def with_engine(engine: Any) -> Any:
    """Stand in for the vendored engine.

    Both callers reach it with `from . import needle_engine`, which resolves
    through the parent package's attribute rather than through `sys.modules`,
    so patching `sys.modules` alone leaves the real ctypes loader in place.
    """
    return patch.object(sys.modules[PACKAGE], "needle_engine", engine)


@pytest.fixture
def fake_engine() -> Any:
    """A stand-in for the vendored `needle_engine` package."""
    engine = MagicMock()
    engine.Needle.return_value = MagicMock()
    return engine


def _loaded(runner: NeedleRunner, engine: Any) -> NeedleRunner:
    with (
        with_engine(engine),
        patch(f"{RUNNER}.engine_lib.bind_library", return_value="/tmp/libneedle.so"),
    ):
        runner.load()
    return runner


# -- which model, and which tools ---------------------------------------------


def test_nothing_configured_means_the_bundled_hebrew_adapter(
    fake_engine: Any
) -> None:
    """Not the base model: the base model does not understand Hebrew at all."""
    runner = _loaded(NeedleRunner(weights=None, config_path="/config"), fake_engine)
    assert runner.weights == str(BUNDLED_WEIGHTS)


def test_a_configured_path_wins(
    fake_engine: Any, tmp_path: pathlib.Path
) -> None:
    mine = tmp_path / "mine.cact"
    mine.write_bytes(b"my own fine-tune")
    runner = _loaded(NeedleRunner(weights=str(mine), config_path=None), fake_engine)
    assert runner.weights == str(mine)


def test_no_weights_anywhere_leaves_the_base_model(
    fake_engine: Any, tmp_path: pathlib.Path
) -> None:
    with patch(f"{RUNNER}.BUNDLED_WEIGHTS", tmp_path / "absent.cact"):
        runner = _loaded(NeedleRunner(weights=None, config_path=None), fake_engine)
    assert runner.weights is None


def test_only_a_shortlist_of_tools_is_ever_declared(fake_engine: Any) -> None:
    """The grammar is built from the declared tools, so this is the safety rail."""
    from custom_components.needle_assist import tool_router

    runner = _loaded(NeedleRunner(weights=None, config_path=None), fake_engine)
    declared = fake_engine.Needle.call_args.kwargs["tools"]

    assert len(declared) <= tool_router.MAX_TOOLS
    assert len(runner._tools) > tool_router.MAX_TOOLS      # out of a bigger catalogue


def test_completing_before_loading_is_an_error_not_a_crash() -> None:
    with pytest.raises(RuntimeError, match="load"):
        NeedleRunner().complete("תדליק את האור")


def test_each_utterance_starts_from_a_clean_window(fake_engine: Any) -> None:
    """A 256-token window has no room for a previous turn's history."""
    runner = _loaded(NeedleRunner(weights=None, config_path=None), fake_engine)
    agent = fake_engine.Needle.return_value

    with patch(f"{RUNNER}.safe_complete", return_value={"function_calls": []}):
        runner.complete("תדליק את האור בסלון")

    assert agent.reset.called


def test_an_engine_that_returns_something_other_than_a_dict_is_refused(
    fake_engine: Any
) -> None:
    runner = _loaded(NeedleRunner(weights=None, config_path=None), fake_engine)
    with (
        patch(f"{RUNNER}.safe_complete", return_value="<html>gateway timeout"),
        pytest.raises(RuntimeError, match="unexpected engine response"),
    ):
        runner.complete("תדליק את האור בסלון")


def test_the_agent_cache_does_not_grow_without_bound(fake_engine: Any) -> None:
    runner = _loaded(NeedleRunner(weights=None, config_path=None), fake_engine)
    for index in range(NeedleRunner._MAX_CACHED_AGENTS + 5):
        runner._agent_for([f"tool_{index}"])
    assert len(runner._agents) <= NeedleRunner._MAX_CACHED_AGENTS


# -- reading the envelope ------------------------------------------------------


def test_an_empty_call_list_is_a_refusal_and_a_failure_is_not() -> None:
    """Both look the same until `success` is read; conflating them hid a bad export."""
    refusal = {"function_calls": [], "success": True}
    broken = {"function_calls": [], "success": False,
              "error": "tool call truncated: token budget exhausted"}

    assert NeedleRunner.calls_of(refusal) == []
    assert NeedleRunner.failed(refusal) is None
    assert NeedleRunner.calls_of(broken) == []
    assert "truncated" in (NeedleRunner.failed(broken) or "")


def test_junk_in_the_call_list_is_dropped() -> None:
    result = {"function_calls": [
        {"name": "light_turn_on", "arguments": {}},
        {"arguments": {}},          # no name at all
        "not a dict",
    ]}
    assert [c["name"] for c in NeedleRunner.calls_of(result)] == ["light_turn_on"]


# -- the ctypes boundary -------------------------------------------------------


def _fake_lib(payload: bytes) -> Any:
    library = MagicMock()

    def _complete(text: bytes, tokens: int, buffer: Any, size: int) -> int:
        buffer.value = payload
        return len(payload)

    library.needle_complete.side_effect = _complete
    return library


def test_a_hebrew_answer_truncated_mid_character_still_parses() -> None:
    """The engine cuts its reasoning field mid-sequence; strict decode raises."""
    envelope = json.dumps(
        {"function_calls": [{"name": "light_turn_on", "arguments": {}}],
         "success": True, "reasoning": "מדליק את הא"},
        ensure_ascii=False,
    ).encode("utf-8")
    mangled = envelope[:-3] + b"\xd7" + envelope[-2:]   # a lone lead byte

    agent = MagicMock()
    agent._buffer = MagicMock()
    agent._weights = None
    engine = MagicMock()
    engine._lib.return_value = _fake_lib(mangled)

    with with_engine(engine):
        result = needle_compat.safe_complete(agent, "תדליק את האור", 192)

    assert result["function_calls"][0]["name"] == "light_turn_on"


def test_confidence_is_nulled_for_tuned_weights() -> None:
    """Upstream does the same: fine-tuning never updates the confidence head."""
    envelope = json.dumps({"function_calls": [], "confidence": 0.9}).encode()
    agent = MagicMock()
    agent._buffer = MagicMock()
    agent._weights = "/config/needle_he.cact"
    engine = MagicMock()
    engine._lib.return_value = _fake_lib(envelope)

    with with_engine(engine):
        result = needle_compat.safe_complete(agent, "תדליק את האור", 192)

    assert result["confidence"] is None


def test_a_negative_return_code_is_raised_not_ignored() -> None:
    agent = MagicMock()
    agent._buffer = MagicMock()
    engine = MagicMock()
    engine._lib.return_value.needle_complete.return_value = -7

    with with_engine(engine), pytest.raises(RuntimeError, match="code -7"):
        needle_compat.safe_complete(agent, "תדליק את האור", 192)


def test_an_unparseable_envelope_says_so() -> None:
    agent = MagicMock()
    agent._buffer = MagicMock()
    engine = MagicMock()
    engine._lib.return_value = _fake_lib(b"{not json at all")

    with with_engine(engine), pytest.raises(RuntimeError, match="unparseable envelope"):
        needle_compat.safe_complete(agent, "תדליק את האור", 192)


# -- fetching the native library ----------------------------------------------

LIBRARY = b"the native library"


def _wheel_bytes(payload: bytes = LIBRARY) -> bytes:
    """A wheel holding ``payload`` where this machine's library belongs."""
    from custom_components.needle_assist.needle_engine.agent import fetch

    member = "needle/" + fetch._lib_name_for(engine_lib._platform_tag())
    wheel = io.BytesIO()
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(member, payload)
    return wheel.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> bytes:
    """Pin this machine's platform to a stand-in wheel; return its bytes.

    The real digests belong to 14 MB libraries nobody downloads in a test, so
    the table is pointed at the stand-in instead. What is under test is that
    the table is consulted, not what is in it.
    """

    wheel = _wheel_bytes()
    monkeypatch.setitem(engine_lib._PINNED, engine_lib._platform_tag(),
                        engine_lib._Pin(_sha(wheel), _sha(LIBRARY)))
    return wheel


def _urlopen(body: bytes) -> MagicMock:
    response = MagicMock()
    response.read.return_value = body
    response.__enter__ = lambda self: self
    response.__exit__ = lambda *args: None
    return response


def _on_disk(tmp_path: pathlib.Path, payload: bytes) -> pathlib.Path:
    target = engine_lib.library_path(str(tmp_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target


def _elf(interpreter: bytes, *, is_64: bool = True) -> bytes:
    """A minimal ELF executable whose only program header is PT_INTERP."""
    magic = b"\x7fELF"
    if is_64:
        header = (magic + bytes([2, 1, 1]) + bytes(9)
                  + struct.pack("<HHIQQQIHHHHHH",
                                2, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0))
        program = struct.pack("<IIQQQQQQ", 3, 4, 120, 0, 0,
                              len(interpreter) + 1, len(interpreter) + 1, 1)
    else:
        header = (magic + bytes([1, 1, 1]) + bytes(9)
                  + struct.pack("<HHIIIIIHHHHHH",
                                2, 3, 1, 0, 52, 0, 0, 52, 32, 1, 0, 0, 0))
        program = struct.pack("<IIIIIIII", 3, 84, 0, 0,
                              len(interpreter) + 1, len(interpreter) + 1, 4, 1)
    return header + program + interpreter + b"\0"


@pytest.mark.parametrize("is_64", [True, False])
@pytest.mark.parametrize("loader", [b"/lib/ld-musl-x86_64.so.1",
                                    b"/lib64/ld-linux-x86-64.so.2"])
def test_the_elf_interpreter_is_read_from_the_program_header(
    tmp_path: pathlib.Path, loader: bytes, is_64: bool
) -> None:
    binary = tmp_path / "python3"
    binary.write_bytes(_elf(loader, is_64=is_64))
    assert engine_lib._elf_interpreter(str(binary)) == loader.decode()


def test_something_that_is_not_elf_has_no_interpreter(
    tmp_path: pathlib.Path
) -> None:
    script = tmp_path / "python3"
    script.write_bytes(b"#!/bin/sh\nexec python3.14 \"$@\"\n")
    assert engine_lib._elf_interpreter(str(script)) is None
    assert engine_lib._elf_interpreter(str(tmp_path / "missing")) is None


@pytest.mark.skipif(sys.platform != "linux", reason="reads this machine's ELF")
def test_this_machine_is_read_from_its_own_interpreter() -> None:
    """The CI runner is glibc, and its Python names ld-linux itself."""
    interpreter = engine_lib._elf_interpreter(os.path.realpath(sys.executable))
    libc = engine_lib._libc()
    if interpreter is not None:
        assert libc.evidence == f"ELF interpreter {interpreter}"
    assert libc.name == ("musl" if "musl" in (interpreter or "") else "glibc")


@pytest.mark.parametrize(
    ("interpreter", "libc_ver", "maps", "musl_loader", "expected"),
    [
        # Issue #1: Home Assistant OS on Python 3.14. libc_ver names musl, and
        # the code before 1.10.3 read any answer at all as glibc.
        ("/lib/ld-musl-x86_64.so.1", ("musl", "1"), b"", False, "musl"),
        # The same machine with the binary unreadable: libc_ver still decides.
        (None, ("musl", "1"), b"", False, "musl"),
        # libc_ver answers something that is neither name - the 1.10.3 code
        # took that for glibc too. It is skipped, and the maps decide.
        (None, ("libc", ""), b"7f00 r-xp /lib/ld-musl-x86_64.so.1", False, "musl"),
        # Python 3.13 and older on Alpine: libc_ver is empty.
        (None, ("", ""), b"7f00 r-xp /lib/ld-musl-x86_64.so.1", False, "musl"),
        # Nothing readable at all, but a musl loader is installed.
        (None, ("", ""), b"", True, "musl"),
        # glibc, from every source in turn.
        ("/lib64/ld-linux-x86-64.so.2", ("musl", "1"), b"", True, "glibc"),
        (None, ("glibc", "2.41"), b"", False, "glibc"),
        (None, ("", ""), b"7f00 r-xp /lib/x86_64-linux-gnu/libc.so.6", True,
         "glibc"),
        (None, ("", ""), b"", False, "glibc"),
    ],
)
def test_musl_is_recognised_whatever_python_says(
    monkeypatch: pytest.MonkeyPatch,
    interpreter: str | None,
    libc_ver: tuple[str, str],
    maps: bytes,
    musl_loader: bool,
    expected: str,
) -> None:
    """A glibc wheel on Alpine fails to load: ld-linux-x86-64.so.2 is missing."""
    monkeypatch.setattr(engine_lib.sys, "platform", "linux")
    monkeypatch.setattr(engine_lib, "_elf_interpreter", lambda path: interpreter)
    monkeypatch.setattr(engine_lib.platform, "libc_ver", lambda: libc_ver)
    monkeypatch.setattr(engine_lib.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        engine_lib.glob, "glob",
        lambda pattern: ["/lib/ld-musl-x86_64.so.1"] if musl_loader else [])
    real_open = open

    def fake_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if path == "/proc/self/maps":
            if not maps:
                raise OSError("no procfs")
            return io.BytesIO(maps)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    assert engine_lib._libc().name == expected
    family = "musllinux_1_2_" if expected == "musl" else "manylinux2014_"
    assert engine_lib._platform_tag() == family + "x86_64"
    assert engine_lib._wheel_for_this_machine().url.endswith(
        f"cactus_needle-2.0.2-py3-none-{family}x86_64.whl")


def test_the_wheel_comes_from_one_fixed_commit_not_from_main() -> None:
    """`resolve/main` is whatever the repository holds on the day of install."""
    url = engine_lib._wheel_for_this_machine().url
    assert "/resolve/main/" not in url
    assert f"/resolve/{engine_lib._REVISION}/" in url
    assert len(engine_lib._REVISION) == 40
    int(engine_lib._REVISION, 16)


def test_an_engine_already_on_disk_is_not_downloaded_again(
    tmp_path: pathlib.Path, pinned: bytes
) -> None:
    target = _on_disk(tmp_path, LIBRARY)

    with patch("urllib.request.urlopen", side_effect=AssertionError("downloaded!")):
        assert engine_lib.ensure_library(str(tmp_path)) == str(target)


def test_a_library_on_disk_that_is_not_the_release_is_replaced(
    tmp_path: pathlib.Path, pinned: bytes
) -> None:
    """Swapped, truncated or copied from the wrong wheel: never loaded."""
    target = _on_disk(tmp_path, b"something else entirely")

    with patch("urllib.request.urlopen", return_value=_urlopen(pinned)) as fetched:
        assert engine_lib.ensure_library(str(tmp_path)) == str(target)

    fetched.assert_called_once()
    assert target.read_bytes() == LIBRARY


def test_the_library_is_extracted_from_the_wheel_and_renamed_into_place(
    tmp_path: pathlib.Path, pinned: bytes
) -> None:
    """Written beside the target and renamed, so a broken download is never loaded."""
    with patch("urllib.request.urlopen", return_value=_urlopen(pinned)):
        path = engine_lib.ensure_library(str(tmp_path))

    assert pathlib.Path(path).read_bytes() == LIBRARY
    # No .part file survives.
    assert not list(pathlib.Path(path).parent.glob("*.part"))


def test_a_wheel_that_is_not_the_release_is_refused_before_anything_is_written(
    tmp_path: pathlib.Path, pinned: bytes
) -> None:
    tampered = _wheel_bytes(b"a different library")

    with (
        patch("urllib.request.urlopen", return_value=_urlopen(tampered)),
        pytest.raises(RuntimeError, match="SHA-256"),
    ):
        engine_lib.ensure_library(str(tmp_path))

    assert not engine_lib.library_path(str(tmp_path)).exists()
    assert not list(tmp_path.rglob("*.part"))


def test_a_library_that_is_not_the_release_is_refused_even_in_the_right_wheel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both digests are checked: the wheel's alone would trust its contents."""

    wheel = _wheel_bytes(b"a different library")
    monkeypatch.setitem(engine_lib._PINNED, engine_lib._platform_tag(),
                        engine_lib._Pin(_sha(wheel), _sha(LIBRARY)))

    with (
        patch("urllib.request.urlopen", return_value=_urlopen(wheel)),
        pytest.raises(RuntimeError, match="library's SHA-256"),
    ):
        engine_lib.ensure_library(str(tmp_path))

    assert not engine_lib.library_path(str(tmp_path)).exists()


def test_a_platform_with_no_digest_gets_no_engine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.delitem(engine_lib._PINNED, engine_lib._platform_tag())

    with (
        patch("urllib.request.urlopen", side_effect=AssertionError("downloaded!")),
        pytest.raises(RuntimeError, match="no verified Needle engine"),
    ):
        engine_lib.ensure_library(str(tmp_path))


def test_a_download_that_fails_explains_how_to_do_it_by_hand(
    tmp_path: pathlib.Path
) -> None:
    with (
        patch("urllib.request.urlopen", side_effect=OSError("no route to host")),
        pytest.raises(RuntimeError, match="extract"),
    ):
        engine_lib.ensure_library(str(tmp_path))


def test_binding_points_the_vendored_loader_at_our_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, pinned: bytes
) -> None:
    target = _on_disk(tmp_path, LIBRARY)
    monkeypatch.delenv("NEEDLE_LIB_PATH", raising=False)

    assert engine_lib.bind_library(str(tmp_path)) == str(target)
    import os
    assert os.environ["NEEDLE_LIB_PATH"] == str(target)


# -- fetching it over Home Assistant's own session -----------------------------


async def test_the_only_network_call_goes_through_the_shared_session(
    hass: Any, aioclient_mock: Any, tmp_path: pathlib.Path, pinned: bytes
) -> None:
    """Once per engine version, on a fresh install, and never again."""
    aioclient_mock.get(engine_lib._wheel_for_this_machine().url, content=pinned)

    path = await engine_lib.async_ensure_library(hass, str(tmp_path))

    assert pathlib.Path(path).read_bytes() == LIBRARY
    assert len(aioclient_mock.mock_calls) == 1


async def test_an_engine_already_on_disk_is_never_fetched(
    hass: Any, aioclient_mock: Any, tmp_path: pathlib.Path, pinned: bytes
) -> None:
    target = _on_disk(tmp_path, LIBRARY)

    assert await engine_lib.async_ensure_library(hass, str(tmp_path)) == str(target)
    assert aioclient_mock.mock_calls == []


async def test_a_tampered_download_over_the_shared_session_is_refused(
    hass: Any, aioclient_mock: Any, tmp_path: pathlib.Path, pinned: bytes
) -> None:
    aioclient_mock.get(engine_lib._wheel_for_this_machine().url,
                       content=_wheel_bytes(b"a different library"))

    with pytest.raises(RuntimeError, match="SHA-256"):
        await engine_lib.async_ensure_library(hass, str(tmp_path))

    assert not engine_lib.library_path(str(tmp_path)).exists()


async def test_a_failed_fetch_explains_how_to_install_it_by_hand(
    hass: Any, aioclient_mock: Any, tmp_path: pathlib.Path
) -> None:
    aioclient_mock.get(engine_lib._wheel_for_this_machine().url, status=404)

    with pytest.raises(RuntimeError, match="extract"):
        await engine_lib.async_ensure_library(hass, str(tmp_path))
