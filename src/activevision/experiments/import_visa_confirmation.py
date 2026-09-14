"""Import a deterministic VisA subset without asserting unknown exposure history."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile

import pandas as pd
from PIL import Image

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file

SOURCE = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
REVISION = "2a692ab575001cbde74d402d897a7286086c6199"
METADATA_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"


def select_sources(table, per_class=5):
    required = {"object", "split", "label", "image"}
    if required - set(table) or per_class < 1:
        raise ValueError("invalid VisA metadata or per-class count")
    table = table.loc[table.split == "test"].copy()
    if table.empty or table[list(required)].isna().any().any():
        raise ValueError("missing VisA test metadata")
    if not table.label.isin(["normal", "anomaly"]).all() or table.image.duplicated().any():
        raise ValueError("invalid labels or duplicate image paths")
    for value in table.image:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
            raise ValueError("unsafe image path")
    selected = []
    for category, group in table.groupby("object", sort=True):
        for label in ("normal", "anomaly"):
            candidates = group.loc[group.label == label].copy()
            if len(candidates) < per_class:
                raise ValueError(f"insufficient {category}/{label} sources")
            candidates["order"] = candidates.image.map(
                lambda value: hashlib.sha256(("activevision-visa-v1:" + value).encode()).hexdigest())
            selected.append(candidates.sort_values(["order", "image"]).head(per_class))
    return pd.concat(selected, ignore_index=True).drop(columns="order")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=5)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new import directory")
    if sha256_file(args.split_csv) != METADATA_SHA256:
        raise ValueError("VisA metadata differs from the pinned official revision")
    selected = select_sources(pd.read_csv(args.split_csv), args.per_class)
    args.output.mkdir(parents=True)
    wanted = set(selected.image)
    found = set()
    with tarfile.open(args.archive, "r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            if name in found or not member.isfile() or not 0 < member.size <= 50_000_000:
                raise ValueError("duplicate, non-regular, or oversized selected archive member")
            destination = args.output / "images" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
            with Image.open(destination) as image:
                image.verify()
            found.add(name)
    if found != wanted:
        raise ValueError(f"archive missing {len(wanted - found)} selected images")
    inventory = pd.DataFrame({
        "confirmation_id": selected.image.map(lambda value: "visa:" + value),
        "dataset_id": "visa_20220922", "category": selected.object,
        "sample_path": selected.image.map(lambda value: "images/" + value),
        "label": selected.label.map({"normal": 0, "anomaly": 1}),
    })
    atomic_write_csv(args.output / "inventory.csv", inventory)
    now = datetime.now(timezone.utc).isoformat()
    atomic_write_json(args.output / "receipt.json", {
        "status": "ACQUIRED_NOT_ATTESTED_NOT_FROZEN", "imported_at": now,
        "acquisition_uri": SOURCE, "metadata_revision": REVISION,
        "archive_sha256": sha256_file(args.archive), "metadata_sha256": sha256_file(args.split_csv),
        "inventory_sha256": sha256_file(args.output / "inventory.csv"),
        "selection": "sha256(activevision-visa-v1:path), test only, per category and label",
        "per_class": args.per_class, "sources": len(inventory),
        "license": "CC BY 4.0 per official amazon-science/spot-diff README",
        "prior_exposure_verified": False,
    })
    atomic_write_json(args.output / "acquisition.pending.json", {
        "custodian": None, "acquisition_uri": SOURCE, "acquired_at": now,
        "declared_at": None, "used_for_development": None, "prior_model_evaluations": None,
        "receipt_sha256": sha256_file(args.output / "receipt.json"),
    })
    print(f"Imported {len(inventory)} images; genuine custodian exposure declaration required before freezing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
