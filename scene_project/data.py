"""Safe extraction, RGB readability audit, and persistent stratified partitions."""

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["buildings", "desert", "forest", "glacier", "mountain", "sea", "street"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def visible(path):
    return not any(p.startswith(".") or p == "__MACOSX" for p in path.parts)


def find_root(base, kind):
    candidates = (
        base / "Data" / kind / kind,
        base / "Data" / kind,
        base / kind / kind,
        base / kind,
    )
    for root in candidates:
        if root.is_dir() and any((root / c).is_dir() for c in CLASSES):
            return root
    for root in sorted(
        p for p in base.glob(f"**/{kind}") if visible(p.relative_to(base))
    ):
        if root.is_dir() and any((root / c).is_dir() for c in CLASSES):
            return root
    return None


@lru_cache(maxsize=32)
def _manifest_split_root(data_dir, split):
    return find_root(data_dir, split)


def resolve_image_path(data_dir, manifest_path):
    """Resolve a DATA_DIR-relative image path, including published legacy manifests."""
    relative = Path(manifest_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Image paths must be relative to DATA_DIR: {manifest_path}")
    direct = data_dir / relative
    if direct.is_file():
        return direct
    # The published runs retain their original manifest bytes and fingerprints.
    # Rebase by split and class when the dataset has a different outer wrapper.
    for index, part in enumerate(relative.parts):
        if part not in ("seg_train", "seg_test"):
            continue
        suffix = relative.parts[index + 1 :]
        if len(suffix) >= 2 and suffix[0] in CLASSES:
            root = _manifest_split_root(data_dir, part)
            candidate = root.joinpath(*suffix) if root else direct
            if candidate.is_file():
                return candidate
            break
    raise FileNotFoundError(f"Image not found under DATA_DIR: {manifest_path}")


def extract(base, kind):
    existing = find_root(base, kind)
    if existing is not None:
        return existing
    destination = base / kind
    if kind == "seg_train":
        for cls in CLASSES:
            candidates = sorted(
                p for p in base.glob(f"**/{cls}.zip") if visible(p.relative_to(base))
            )
            if not candidates:
                continue
            with zipfile.ZipFile(candidates[0]) as archive:
                for member in archive.infolist():
                    path = Path(member.filename)
                    if (
                        member.is_dir()
                        or not visible(path)
                        or path.suffix.lower() not in EXTENSIONS
                    ):
                        continue
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError(f"Unsafe ZIP path: {path}")
                    # Each provided training archive has images at its root.
                    relative = Path(*path.parts[1:]) if path.parts[0] == cls else path
                    target = destination / cls / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    else:
        candidates = sorted(
            p for p in base.glob("**/seg_test.zip") if visible(p.relative_to(base))
        )
        if candidates:
            with zipfile.ZipFile(candidates[0]) as archive:
                for member in archive.infolist():
                    path = Path(member.filename)
                    if (
                        member.is_dir()
                        or not visible(path)
                        or path.suffix.lower() not in EXTENSIONS
                    ):
                        continue
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError(f"Unsafe ZIP path: {path}")
                    class_positions = [
                        i for i, p in enumerate(path.parts) if p in CLASSES
                    ]
                    if len(class_positions) != 1:
                        raise ValueError(f"Unknown test class in {path}")
                    if kind in path.parts[: class_positions[0]]:
                        # Keep wrappers shipped in the official test archive.
                        target = base / path
                    else:
                        target = destination / Path(*path.parts[class_positions[0] :])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    return find_root(base, kind)


def scan(root, base):
    records, bad = [], []
    if root is None:
        return records, bad, []
    unknown = sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and visible(p.relative_to(root)) and p.name not in CLASSES
    )
    for index, cls in enumerate(CLASSES):
        for path in sorted((root / cls).glob("**/*")):
            if (
                not path.is_file()
                or not visible(path.relative_to(root))
                or path.suffix.lower() not in EXTENSIONS
            ):
                continue
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.load()
                    width, height = image.size
                    if min(width, height) < 1:
                        raise ValueError("Empty image")
                records.append(
                    dict(
                        path=str(path.relative_to(base)),
                        label=index,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        width=width,
                        height=height,
                    )
                )
            except Exception as error:
                bad.append(dict(path=str(path.relative_to(base)), error=str(error)))
    return records, bad, unknown


def prepare(base, output, seed=552, refresh=False):
    base, output = Path(base).resolve(), Path(output)
    if not base.is_dir():
        raise FileNotFoundError(f"DATA_DIR is not a directory: {base}")
    train_root = extract(base, "seg_train")
    test_extraction_errors = []
    try:
        test_root = extract(base, "seg_test")
    except (zipfile.BadZipFile, OSError, ValueError) as error:
        test_root = find_root(base, "seg_test")
        test_extraction_errors.append(str(error))
    training, train_bad, train_unknown = scan(train_root, base)
    testing, test_bad, test_unknown = scan(test_root, base)

    def counts(rows):
        return {c: sum(r["label"] == i for r in rows) for i, c in enumerate(CLASSES)}

    if train_bad or train_unknown or any(n < 2 for n in counts(training).values()):
        raise ValueError(
            f"Invalid training set: unreadable={train_bad}, unknown={train_unknown}, counts={counts(training)}"
        )
    fingerprint = digest(training)
    manifest_path = output / "split_manifest.json"
    if manifest_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text())
        if manifest["training_fingerprint"] != fingerprint or manifest["seed"] != seed:
            raise ValueError(
                "Training data/seed changed; use --refresh explicitly to replace the manifest."
            )
    else:
        rng = np.random.default_rng(seed)
        manifest = dict(
            seed=seed,
            validation_fraction=0.2,
            class_to_index=dict(zip(CLASSES, range(7))),
            training_fingerprint=fingerprint,
            train=[],
            validation=[],
        )
        for index in range(7):
            rows = [r for r in training if r["label"] == index]
            order = rng.permutation(len(rows))
            n_val = round(len(rows) * 0.2)
            manifest["validation"].extend(rows[j] for j in order[:n_val])
            manifest["train"].extend(rows[j] for j in order[n_val:])
        write_json(manifest_path, manifest)
    test_complete = (
        bool(test_root)
        and all(counts(testing).values())
        and not test_bad
        and not test_unknown
        and not test_extraction_errors
    )
    # Never split training rows into the official test partition.
    test_manifest = dict(
        complete=bool(test_complete),
        root=test_root.relative_to(base).as_posix() if test_root else None,
        class_to_index=manifest["class_to_index"],
        records=testing,
        fingerprint=digest(testing),
    )
    write_json(output / "test_manifest.json", test_manifest)
    write_json(output / "class_to_index.json", manifest["class_to_index"])
    train_hashes = {r["sha256"] for r in training}
    overlap = train_hashes & {r["sha256"] for r in testing}
    cross_split = {r["sha256"] for r in manifest["train"]} & {
        r["sha256"] for r in manifest["validation"]
    }
    groups = defaultdict(list)
    for split, rows in [
        ("train", manifest["train"]),
        ("validation", manifest["validation"]),
        ("test", testing),
    ]:
        for row in rows:
            groups[row["sha256"]].append(
                {"split": split, "path": row["path"], "label": row["label"]}
            )
    duplicate_groups = {h: rows for h, rows in groups.items() if len(rows) > 1}
    write_json(output / "duplicate_groups.json", duplicate_groups)
    audit = dict(
        training_root=train_root.relative_to(base).as_posix(),
        test_root=test_root.relative_to(base).as_posix() if test_root else None,
        training_counts=counts(training),
        train_counts=counts(manifest["train"]),
        validation_counts=counts(manifest["validation"]),
        test_counts=counts(testing),
        total_training=len(training),
        total_test=len(testing),
        expected_training_total=16034,
        expected_training_total_matches=len(training) == 16034,
        unreadable_train=train_bad,
        unreadable_test=test_bad,
        unknown_test_directories=test_unknown,
        test_extraction_errors=test_extraction_errors,
        test_complete=bool(test_complete),
        train_test_duplicate_hashes=len(overlap),
        train_validation_duplicate_hashes=len(cross_split),
        duplicate_training_files=len(training) - len(train_hashes),
        duplicate_hash_groups=len(duplicate_groups),
        conflicting_label_hash_groups=sum(
            len({r["label"] for r in rows}) > 1 for rows in duplicate_groups.values()
        ),
        training_sizes=dict(Counter(f"{r['width']}x{r['height']}" for r in training)),
    )
    write_json(output / "data_audit.json", audit)
    print(json.dumps(audit, indent=2))
    return audit
