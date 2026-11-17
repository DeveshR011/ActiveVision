"""The ``activevision`` command: export a confirmed policy, verify a bundle, inspect images, open the application.

    activevision export-bundle outputs/deploy/cad3_g5     (from the repository root, where the sealed artifacts are)
    activevision verify
    activevision inspect part.png --category Copper_Stator
    activevision inspect folder/ --category Copper_Stator --csv results.csv --audit audit.jsonl
    activevision gui
"""

import argparse
import csv
import json
import sys
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def default_bundle():
    """Beside the packaged application, or the repository's export location."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "bundle"
    return Path("outputs/deploy/cad3_g5")


def images_in(path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return [path]


def parse_simulation(text):
    """``lowlight:4`` to ("lowlight", 4); None stays None."""
    if not text:
        return None
    axis, _, severity = text.partition(":")
    return axis, int(severity)


def inspect_files(inspector, paths, category, simulation=None, audit=None):
    """Inspect each file; yields one audit record per image, appending it to ``audit`` when given."""
    from activevision.deploy import inspector as runtime
    for path in paths:
        try:
            capture, digest = runtime.read_capture(path)
        except (OSError, ValueError) as error:  # unreadable, or smaller than 512 px
            raise ValueError(f"{path}: {error}") from error
        if simulation:
            capture = runtime.simulate(capture, digest, *simulation)
        decision = inspector.inspect(capture, category)
        record = runtime.audit_record(inspector.bundle, decision, path, digest,
                                      f"{simulation[0]}:{simulation[1]}" if simulation else None)
        if audit:
            runtime.append_jsonl(audit, record)
        if record["category_hint"]:
            print(f"activevision: {path} is in a folder named {record['category_hint']}, but was inspected as "
                  f"{category}", file=sys.stderr)
        yield record


def write_csv(path, records):
    columns = [k for k in records[0] if k != "steps"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    from activevision.deploy import bundle as bundles
    parser = argparse.ArgumentParser(prog="activevision", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export-bundle", help="export the confirmed 3CAD g5 policy from its sealed artifacts")
    export.add_argument("output", type=Path)
    export.add_argument("--samples", type=int, default=2, help="demonstration images per category and class")
    for name, text in (("verify", "check a bundle's hashes and print its authorisation"),
                       ("inspect", "inspect an image or a folder of images"), ("gui", "open the application")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--bundle", type=Path, default=default_bundle())
        if name == "inspect":
            command.add_argument("path", type=Path)
            command.add_argument("--category", required=True)
            command.add_argument("--simulate", metavar="AXIS:SEVERITY", help="for example lowlight:4 or blur:3")
            command.add_argument("--csv", type=Path)
            command.add_argument("--audit", type=Path, help="append one JSON line per decision")
            command.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args(argv)

    if args.command == "export-bundle":
        exported = bundles.export_g5(args.output, args.samples)
        print(f"Exported {exported.manifest['name']} to {exported.root} (bundle {exported.sha256[:12]})")
        return 0
    if args.command == "gui":
        from activevision.deploy import gui
        return gui.main(["--bundle", str(args.bundle)])
    loaded = bundles.load(args.bundle)
    if args.command == "verify":
        authorization = loaded.manifest["authorization"]
        print(json.dumps({"bundle_sha256": loaded.sha256, "name": loaded.manifest["name"],
                          "files_verified": len(loaded.manifest["files"]), "status": authorization["status"],
                          "checks_passed": f"{sum(c['passed'] for c in authorization['checks'])} of "
                                           f"{len(authorization['checks'])}",
                          "scope": authorization["scope"]}, indent=2))
        return 0
    from activevision.deploy.inspector import Inspector
    paths = images_in(args.path)
    if not paths:
        parser.error(f"no images in {args.path}")
    records = []
    try:
        for record in inspect_files(Inspector(loaded, args.device), paths, args.category,
                                    parse_simulation(args.simulate), args.audit):
            records.append(record)
            print(json.dumps({k: record[k] for k in ("image", "verdict", "label", "confidence", "condition",
                                                     "restoration", "fused", "second_look", "in_scope",
                                                     "cost_units")}), flush=True)
    except ValueError as error:
        print(f"activevision: {error}", file=sys.stderr)
        return 2
    if args.csv:
        write_csv(args.csv, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
