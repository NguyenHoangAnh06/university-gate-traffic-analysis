# Run after resolving DATASET and SOURCE, before calling verify().
import base64
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from kaggle_baselines.data import METADATA, RELEASE, release_files

P04_PATCH_MARKER = "p04-annotation-patch-manifest.json"
P04_OWNER = "hoanganhnguyen2208"


def find_p04_input(input_root, slug, marker, *, override=None, preferred=None, archive_stem=None):
    if override is not None:
        candidates = [Path(override)]
    elif preferred is not None and (Path(preferred) / marker).is_file():
        return Path(preferred).resolve()
    else:
        candidates = [input_root / "datasets" / P04_OWNER / slug, input_root / slug,
                      *input_root.glob(f"datasets/*/{slug}"), *input_root.glob(f"*/{slug}")]
        candidates += [base / folder for base in tuple(candidates)
                       for folder in (slug, archive_stem) if folder]
    found = {candidate.resolve() for candidate in candidates if (candidate / marker).is_file()}
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one mount for {slug} with {marker}; found {sorted(map(str, found))}")
    return found.pop()


def restore_p04_annotations(original, patch, scratch):
    original, patch, scratch = (Path(path).resolve() for path in (original, patch, scratch))

    def sha_file(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    lock = original / "build_manifest.json"
    if sha_file(lock) != RELEASE:
        raise ValueError("Original Kaggle input differs from the locked P04 release")
    locked = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    transport = json.loads((patch / P04_PATCH_MARKER).read_text(encoding="utf-8"))
    annotations = {name for name in METADATA if name.endswith(".jsonl.gz")}
    if transport["release_sha256"] != RELEASE or set(transport["files"]) != annotations or len(annotations) != 4:
        raise ValueError("Patch manifest does not describe the four locked P04 annotation files")

    restored = {}
    for name in sorted(annotations):
        source, _, filename = name.split("/")
        encoded = f"{source}-{filename.removesuffix('.gz')}.b64"
        details = transport["files"][name]
        size = details["bytes"]
        path = patch / encoded
        if (details["sha256"] != locked[name] or details["base64"] != encoded
                or type(size) is not int or size <= 0):
            raise ValueError(f"Patch metadata differs from the P04 lock: {name}")
        if path.stat().st_size != 4 * ((size + 2) // 3):
            raise ValueError(f"Unexpected Base64 length: {path}")
        restored[name] = path, size

    sources = sorted({name.split("/")[0] for name in annotations})
    links = [name for name in METADATA if "/" not in name]
    links.extend(f"{source}/manifests" for source in sources)
    links.extend(("images", "checksums"))
    if (original / "metadata").is_dir():
        links.append("metadata")

    # The source/version path makes the overlay independent of other mounted datasets.
    key = hashlib.sha256(str(original).encode()).hexdigest()[:16]
    overlay = scratch / f"traffic-detection-p04-restored-{key}"
    if overlay.is_relative_to(original) or overlay.is_relative_to(patch):
        raise ValueError("The overlay must be in writable session storage")
    if shutil.disk_usage(scratch).free < sum(size for _, size in restored.values()):
        raise OSError("Insufficient session space for the four restored GZIP files")

    def directory(path):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink at writable path: {path}")
        path.mkdir(exist_ok=True)

    directory(overlay)
    for source in sources:
        directory(overlay / source)
        directory(overlay / source / "annotations")

    for name in links:
        src, dest = original / name, overlay / name
        if not src.exists():
            raise FileNotFoundError(src)
        if dest.is_symlink():
            if dest.resolve() != src.resolve():
                raise ValueError(f"Overlay link points to a different input: {dest}")
        elif dest.exists():
            raise FileExistsError(f"Refusing to replace a non-link: {dest}")
        else:
            dest.symlink_to(src, target_is_directory=src.is_dir())

    for name, (encoded, expected_size) in restored.items():
        dest = overlay / name
        if dest.is_symlink():
            raise ValueError(f"Unexpected annotation symlink: {dest}")
        digest = hashlib.sha256()
        written = 0
        temporary = None
        try:
            with encoded.open("rb") as inp, tempfile.NamedTemporaryFile(
                    dir=dest.parent, prefix=".restore-", delete=False) as out:
                temporary = Path(out.name)
                while block := inp.read(1024 * 1024):  # Multiple of four Base64 characters.
                    decoded = base64.b64decode(block, validate=True)
                    out.write(decoded)
                    digest.update(decoded)
                    written += len(decoded)
            if written != expected_size or digest.hexdigest() != locked[name]:
                raise ValueError(f"Restored annotation SHA-256 or length differs from P04: {name}")
            temporary.replace(dest)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    release_files(overlay)  # Same existing checker: validates all metadata and class mapping.
    return overlay


P04_INPUT_ROOT = Path("/kaggle/input")
previous_dataset = globals().get("DATASET")
original_hint = (Path(previous_dataset) if previous_dataset is not None
                 and Path(previous_dataset).is_relative_to(P04_INPUT_ROOT) else None)
P04_ORIGINAL = find_p04_input(
    P04_INPUT_ROOT, "traffic-detection-p04", "build_manifest.json",
    override=globals().get("DATASET_OVERRIDE"), preferred=original_hint, archive_stem="detection-dataset",
)
P04_PATCH = find_p04_input(
    P04_INPUT_ROOT, "traffic-detection-p04-patch", P04_PATCH_MARKER,
    override=globals().get("PATCH_OVERRIDE"), archive_stem="detection-p04-annotation-patch",
)
DATASET = restore_p04_annotations(P04_ORIGINAL, P04_PATCH, tempfile.gettempdir())
print("P04 overlay:", DATASET)
print("Four annotation GZIP SHA-256 checks and P04 metadata verification passed.")
