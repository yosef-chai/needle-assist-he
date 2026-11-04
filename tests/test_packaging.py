"""What ships, checked as data rather than by eye.

None of this needs Home Assistant. It exists because every one of these files
is read by something other than Python - the Marketplace reads the manifest and
hacs.json, the frontend
reads the translations, Home Assistant serves the brand images - so a mistake
in one is invisible until an installation fails. `quality_scale.yaml` shipped
for a while without parsing at all, which is what prompted the file.
"""

from __future__ import annotations

import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
COMPONENT = REPO / "custom_components" / "needle_assist"


def _keys(node: dict, prefix: str = "") -> set[str]:
    """Every key in a nested mapping, as dotted paths."""
    found = set()
    for key, value in node.items():
        found.add(prefix + key)
        if isinstance(value, dict):
            found |= _keys(value, prefix + key + ".")
    return found


def test_every_json_file_in_the_repository_parses():
    for path in REPO.rglob("*.json"):
        if ".git" in path.parts:
            continue
        json.loads(path.read_text(encoding="utf-8"))


def test_the_manifest_says_what_hacs_and_hassfest_require():
    manifest = json.loads((COMPONENT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["domain"] == "needle_assist"
    assert manifest["version"].count(".") == 2
    assert manifest["config_flow"] is True
    assert manifest["single_config_entry"] is True
    # The engine is vendored and its library is fetched at runtime, so a
    # requirement here would be a pip install on a machine that may have no
    # compiler. Empty is deliberate; see needle_engine/VENDOR.md.
    assert manifest["requirements"] == []
    # The Marketplace browses by category. hassfest accepts the key for custom
    # integrations since 2026.11.0, and the HACS action fails on an unknown
    # value, so these are the exact keys core uses: Ollama is ai_models,
    # Wyoming is voice_assistants, and this is a local model that is a voice
    # assistant.
    assert manifest["categories"] == ["ai_voice.ai_models",
                                      "ai_voice.voice_assistants"]
    # hassfest wants domain, then name, then the rest in alphabetical order.
    keys = list(manifest)
    assert keys[:2] == ["domain", "name"]
    assert keys[2:] == sorted(keys[2:])
    # GitHub's canonical login is lowercase; a mixed-case one only resolves
    # through a redirect.
    assert manifest["codeowners"] == ["@yosef-chai"]
    # The minimum Home Assistant version goes in hacs.json and nowhere else.
    # hassfest rejects a "homeassistant" key in a custom integration's manifest
    # - it is not in CUSTOM_INTEGRATION_MANIFEST_SCHEMA - and the loader never
    # reads one, so the copy there was both invalid and inert. The Marketplace
    # reads this one, as HACS did, and it has to keep up with what the code
    # actually needs: OptionsFlowWithReload arrived in 2025.8.
    assert "homeassistant" not in manifest
    hacs = json.loads((REPO / "hacs.json").read_text(encoding="utf-8"))
    assert hacs["homeassistant"] == "2025.8.0"
    # Only keys the Marketplace documents. `render_readme` was HACS 1's switch
    # between info.md and the README; the README is always what is shown now.
    assert set(hacs) <= {"name", "homeassistant", "content_in_root",
                         "filename", "zip_release", "persistent_directory",
                         "hide_default_branch", "hacs", "country"}


def test_every_translation_carries_every_string():
    base = _keys(json.loads((COMPONENT / "strings.json").read_text(encoding="utf-8")))
    for path in sorted((COMPONENT / "translations").glob("*.json")):
        have = _keys(json.loads(path.read_text(encoding="utf-8")))
        assert have == base, f"{path.name}: {base ^ have}"


def test_the_dialogs_are_written_to_one_pattern():
    """"Uniform" as a property of the files rather than a claim about them.

    Three dialogs, two languages, and the only thing that had ever kept them
    in one voice was reading them side by side. The pattern is: no step
    declares a title, because Home Assistant already shows the integration's
    name and a second one in the body reads as a heading repeated; each step
    opens with exactly one sentence saying what it is for; every field carries
    a label that is a noun phrase and not a sentence, and a helper under it
    that is. Both languages, so they cannot drift apart in tone while staying
    identical in keys.
    """
    files = [COMPONENT / "strings.json"]
    files += sorted((COMPONENT / "translations").glob("*.json"))
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for flow, node in doc.items():
            for step, body in (node.get("step") or {}).items():
                where = f"{path.name} {flow}.{step}"
                assert "title" not in body, f"{where}: Home Assistant titles it"
                description = body.get("description", "")
                assert description.endswith("."), f"{where}: description"
                helpers = body.get("data_description") or {}
                for field, label in (body.get("data") or {}).items():
                    assert not label.endswith("."), f"{where}.{field}: label"
                    assert field in helpers, f"{where}.{field}: no helper"
                    assert helpers[field].endswith("."), f"{where}.{field}: helper"


def test_the_hebrew_strings_keep_their_direction_marks():
    """A left-to-right run inside a Hebrew sentence needs one, or the dot of
    ".cact" renders on the wrong side of the word. The marks are invisible, so
    the source spells them as escapes - including here, because a linter is
    right to object to an invisible character in a file it is reading.
    """
    lrm, rlm, backslash = chr(0x200E), chr(0x200F), chr(92)
    raw = (COMPONENT / "translations" / "he.json").read_text(encoding="utf-8")
    hebrew = json.loads(raw)

    assert lrm not in raw and rlm not in raw
    assert backslash + "u200e" in raw
    # One per left-to-right run, and that sentence names four: the two file
    # extensions and the command, which needs one at each end because Hebrew
    # continues after it.
    assert hebrew["config"]["error"]["weights_not_cact"].count(lrm) == 4
    assert hebrew["issues"]["weights_file_missing"]["title"].startswith(rlm)


def test_the_readme_options_table_is_the_options_dialog():
    """The README listed a token default of 192 after the code moved to 320,
    and left the utterance log out entirely. The table is checked against what
    the dialog really shows: one row per field, under the Hebrew label the
    household sees, in the same order, with the defaults the code uses.
    """
    import ast
    import re

    tree = ast.parse((COMPONENT / "const.py").read_text(encoding="utf-8"))
    constants = {
        node.target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    fields = json.loads(
        (COMPONENT / "translations" / "he.json").read_text(encoding="utf-8")
    )["options"]["step"]["init"]["data"]

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    section = readme.split("## אפשרויות", 1)[1].split("\n## ", 1)[0]
    rows = dict(re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \|", section, re.M))

    assert list(rows) == list(fields.values())
    defaults = {
        constants["CONF_MUSIC_PLAYER"]: "ריק",
        constants["CONF_MAX_TOKENS"]: str(constants["DEFAULT_MAX_TOKENS"]),
        constants["CONF_LOG_UTTERANCES"]: "כבוי",
    }
    assert set(defaults) == set(fields)
    for key, label in fields.items():
        assert rows[label] == defaults[key], label
    assert constants["UTTERANCE_LOG"] in section


def test_the_brand_images_are_all_eight_and_are_all_png():
    names = {
        f"{dark}{kind}{scale}.png"
        for dark in ("", "dark_")
        for kind in ("icon", "logo")
        for scale in ("", "@2x")
    }
    brand = COMPONENT / "brand"
    assert {p.name for p in brand.glob("*.png")} == names
    for path in brand.glob("*.png"):
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", path.name
        # The brands specification, read from the IHDR chunk so this runs with
        # nothing installed: square, 256 or 512 for @2x, and RGBA so the
        # background is the theme's rather than a white box.
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        side = 512 if "@2x" in path.name else 256
        assert (width, height) == (side, side), path.name
        assert data[25] == 6, f"{path.name}: not RGBA"
        # Compressed for the web: the haze of near-transparent pixels the JPEG
        # source left behind once made these half again as large.
        assert len(data) < (16_000 if side == 256 else 40_000), path.name


def test_the_readme_installs_through_the_marketplace():
    """The Marketplace replaced HACS in 2026.11, and its My link is the one
    that opens this repository there. The HACS link stays for older cores,
    where the Marketplace does not exist yet. The header logo and badges are
    for GitHub only: the Marketplace shows the brand icon itself, and a
    relative image path has no file to point at inside Home Assistant.
    """
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    query = "?owner=yosef-chai&repository=needle-assist-he&category=integration"
    assert f"redirect/marketplace_repository/{query}" in readme
    assert "badges/marketplace_repository.svg" in readme
    start, end = ("<!-- ha-marketplace:exclude-start -->",
                  "<!-- ha-marketplace:exclude-end -->")
    assert readme.startswith(start)
    header = readme[:readme.index(end)]
    assert "brand/icon.png" in header and "badge.svg" in header
    assert "brand/" not in readme[readme.index(end):]


def test_the_quality_scale_record_parses_and_says_something_about_every_rule():
    yaml = pytest.importorskip("yaml", reason="PyYAML ships with Home Assistant")
    doc = yaml.safe_load((COMPONENT / "quality_scale.yaml").read_text(encoding="utf-8"))
    rules = doc["rules"]
    assert len(rules) > 50
    for name, entry in rules.items():
        status = entry if isinstance(entry, str) else entry["status"]
        assert status in ("done", "exempt", "todo"), name
        # An exemption without a reason is a claim, not a record.
        if status == "exempt":
            assert entry["comment"].strip(), name


def _assigned(path: pathlib.Path, name: str) -> object:
    """The literal value a module assigns to ``name``, read without importing."""
    import ast  # noqa: PLC0415

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        target = getattr(node, "target", None) or (
            node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == name:
            return node.value
    raise AssertionError(f"{path.name} assigns no {name}")


def test_the_engine_digests_are_for_the_engine_that_is_vendored():
    """A vendored engine bump without new digests would refuse every download."""
    import ast  # noqa: PLC0415

    engine_lib = COMPONENT / "engine_lib.py"
    fetch = COMPONENT / "needle_engine" / "agent" / "fetch.py"
    pinned = ast.literal_eval(_assigned(engine_lib, "PINNED_VERSION"))
    vendored = ast.literal_eval(_assigned(fetch, "ENGINE_VERSION"))
    assert pinned == vendored

    table = _assigned(engine_lib, "_PINNED")
    assert isinstance(table, ast.Dict)
    tags = {ast.literal_eval(key) for key in table.keys}
    # Every tag `engine_lib._platform_tag` can return.
    assert tags == {
        f"{family}{arch}"
        for family in ("manylinux2014_", "musllinux_1_2_")
        for arch in ("x86_64", "aarch64")
    } | {"macosx_11_0_arm64", "macosx_11_0_x86_64", "win_amd64", "win_arm64"}
    for pin in table.values:
        assert isinstance(pin, ast.Call)
        for digest in pin.args:
            value = ast.literal_eval(digest)
            assert len(value) == 64 and int(value, 16) >= 0, value

    revision = ast.literal_eval(_assigned(engine_lib, "_REVISION"))
    assert len(revision) == 40 and int(revision, 16) >= 0


# SHA-256 of the four files in the cactus-needle 2.0.5 wheel on PyPI.
UPSTREAM_2_0_5 = {
    "__init__.py":
        "adb9e6e1471bd64208e059ddb0e03c853b9d71e4b1915c0f65c3dbc352304ffa",
    "agent/__init__.py":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "agent/tools.py":
        "8af24fd124c3c9d2434f306e7584db5be53271d768c815ab7c13c8af0ecd29c0",
    "agent/fetch.py":
        "c80f1993490a44b293e7e238b50409ee874c3784fdb554651a748356dcff03e9",
}


def test_the_vendored_engine_is_upstream_byte_for_byte():
    """VENDOR.md promises the copy is never edited, and 1.10.3 broke that by
    patching `fetch._is_musl` in place. The libc decision lives in engine_lib
    now; this keeps the promise checkable without installing the package.
    """
    import hashlib
    vendored = COMPONENT / "needle_engine"
    shipped = {
        path.relative_to(vendored).as_posix()
        for path in vendored.rglob("*.py")
    }
    assert shipped == set(UPSTREAM_2_0_5)
    for name, digest in UPSTREAM_2_0_5.items():
        data = (vendored / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name
