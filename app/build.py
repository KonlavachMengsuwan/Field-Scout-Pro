"""Build the offline Field Scout Pro page from separately supplied assets."""

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys
import zipfile


HERE = Path(__file__).resolve().parent
SCRIPTS = ("mix.js", "overlap.js", "rows.js", "detail.js", "core.js", "browser.js")
MODEL_IDS = {"identity.onnx": "species", "field.onnx": "plant"}


def source(name):
    return (HERE / name).read_text(encoding="utf-8")


def json_script(name):
    data = json.loads(source(name))
    return json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")


def checked_assets(location, custom):
    """Read only allowlisted files. Never unpack or execute anything from a kit."""
    manifest = json.loads(source("assets.json"))
    archive = None
    if not location.is_dir():
        if custom:
            raise ValueError("--custom-models requires a local directory")
        archive = zipfile.ZipFile(location)
    try:
        for name, spec in manifest.items():
            strict = not (custom and name.endswith(".onnx"))
            if archive:
                entry = archive.getinfo(spec["path"])
                size = entry.file_size
            else:
                flat = location / name
                path = flat if flat.is_file() else location / spec["path"]
                size = path.stat().st_size
            if not size or (strict and size != spec["size"]):
                raise ValueError(f"{name} has an unexpected size ({size} bytes)")
            data = archive.read(entry) if archive else path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if strict and digest != spec["sha256"]:
                raise ValueError(f"{name} failed its SHA-256 check")
            if not strict:
                print(f"Custom model   {name}   SHA-256 {digest}")
            yield name, data
    finally:
        if archive:
            archive.close()


def script(text):
    if "</script" in text.lower():
        raise ValueError("Unexpected closing script tag inside JavaScript")
    return "<script>\n" + text + "\n</script>\n"


def runtime(assets):
    for name, data in assets.items():
        if name.endswith(".onnx"):
            element = MODEL_IDS.get(name, Path(name).stem) + "-model"
        elif name.endswith(".wasm"):
            element = "ort-wasm"
        else:
            continue
        yield f'<script type="application/octet-stream" id="{element}">'
        yield base64.b64encode(data).decode("ascii")
        yield "</script>\n"
    ort = assets["ort.wasm.min.js"].decode("utf-8").split("//# sourceMappingURL=")[0]
    yield script(ort)
    settings, labels = json_script("settings.json"), json_script("labels.json")
    yield script(f"const FieldScout = {{settings:{settings},labels:{labels}}};")
    for filename in SCRIPTS:
        yield script(source(filename))


def build(assets, output):
    notices = [
        f"<h3>{html.escape(name)}</h3><pre>{html.escape(data.decode('utf-8'))}</pre>"
        for name, data in assets.items() if name.endswith(".txt")
    ]
    template = source("ui.html")
    for marker, text in {
        "<!--STYLES-->": source("styles.css"),
        "<!--LICENSES-->": "\n".join(notices),
        "<!--INTERFACE-->": script(source("ui.js")),
    }.items():
        if template.count(marker) != 1:
            raise ValueError(f"Expected one {marker} slot in ui.html")
        template = template.replace(marker, text)
    before, after = template.split("<!--RUNTIME-->")
    # Keep binary data out of templates and avoid repeatedly copying the large page.
    with output.open("x", encoding="utf-8", newline="\n") as page:
        try:
            page.write(before)
            page.writelines(runtime(assets))
            page.write(after)
        except BaseException:
            page.close()
            output.unlink(missing_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Detail kit ZIP or local assets directory")
    parser.add_argument("-o", "--output", type=Path, help="new .html file outside this checkout")
    parser.add_argument("--check", action="store_true", help="verify assets without building")
    parser.add_argument("--custom-models", action="store_true",
                        help="allow replacement ONNX files in a directory, retaining runtime checks")
    args = parser.parse_args()
    if not args.check:
        if not args.output or args.output.suffix.lower() != ".html":
            parser.error("specify -o PATH.html or --check")
        if args.output.resolve().is_relative_to(HERE.parent) and (HERE.parent / ".git").exists():
            parser.error("choose an output path outside the repository")
        if args.output.exists():
            parser.error("output already exists, choose another filename")
    try:
        assets = dict(checked_assets(args.assets, args.custom_models))
        print(f"Checked {len(assets)} assets.")
        if not args.check:
            build(assets, args.output)
            print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes).")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

