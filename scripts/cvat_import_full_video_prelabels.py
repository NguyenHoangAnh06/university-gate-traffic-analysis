#!/usr/bin/env python3
"""Import unverified full-video TrackTrack proposals into a separate CVAT review project."""

from __future__ import annotations

import argparse
import csv
import getpass
import io
import json
import os
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

try:
    import requests
except ImportError as exc:  # pragma: no cover - environment-dependent message
    raise SystemExit("Install requests in the annotation environment before running this script.") from exc


PROJECT_NAME = "CampusFlow MOT - full-video pseudo-label review - unverified"
PROJECT_LABELS = [
    "pedestrian",
    "motorcycle",
    "car",
    "bus",
    "truck",
    "person_candidate",
    "bicycle_out_of_scope",
]
RAW_TO_CVAT = {
    "person": "person_candidate",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle_out_of_scope",
}
ATTRIBUTES = [
    {
        "name": "review_status",
        "mutable": False,
        "input_type": "select",
        "default_value": "needs_review",
        "values": ["needs_review", "verified", "ignored", "rejected"],
    },
    {"name": "truncated", "mutable": True, "input_type": "checkbox", "default_value": "false", "values": []},
    {"name": "ignore", "mutable": True, "input_type": "checkbox", "default_value": "false", "values": []},
    {
        "name": "uncertainty_reason",
        "mutable": True,
        "input_type": "select",
        "default_value": "none",
        "values": ["none", "class_ambiguous", "identity_uncertain", "extent_uncertain", "out_of_scope", "other"],
    },
]
PROJECT_LABEL_CONFIG = [{"name": name, "attributes": ATTRIBUTES} for name in PROJECT_LABELS]


class CvatApi:
    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.session = requests.Session()
        self.session.auth = (username, password)
        self.session.headers.update({"Accept": "application/vnd.cvat+json"})

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        response = self.session.request(method, f"{self.base_url}{path}", timeout=(15, 1200), **kwargs)
        if not response.ok:
            raise RuntimeError(f"CVAT API {method} {path} returned {response.status_code}: {response.text[:2000]}")
        return response

    def list_all(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        response = self.request("GET", path, params=params)
        payload = response.json()
        if isinstance(payload, list):
            return payload
        rows = list(payload.get("results", []))
        next_url = payload.get("next")
        while next_url:
            response = self.session.get(urljoin(f"{self.base_url}/", next_url), timeout=(15, 1200))
            if not response.ok:
                raise RuntimeError(f"CVAT pagination returned {response.status_code}: {response.text[:2000]}")
            payload = response.json()
            rows.extend(payload.get("results", []))
            next_url = payload.get("next")
        return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def ensure_project(api: CvatApi) -> int:
    projects = api.list_all("/api/projects", {"search": PROJECT_NAME, "page_size": 100})
    matches = [item for item in projects if item.get("name") == PROJECT_NAME]
    if len(matches) > 1:
        raise RuntimeError(f"Found duplicate CVAT projects named {PROJECT_NAME!r}")
    if matches:
        project_id = int(matches[0]["id"])
        labels = api.list_all("/api/labels", {"project_id": project_id, "page_size": 100})
        labels.sort(key=lambda row: int(row["id"]))
        if [row.get("name") for row in labels] != PROJECT_LABELS:
            raise RuntimeError(f"Existing project labels differ from the review schema: {[r.get('name') for r in labels]}")
        print(f"Using CVAT review project {project_id}")
        return project_id
    project = api.request("POST", "/api/projects", json={"name": PROJECT_NAME, "labels": PROJECT_LABEL_CONFIG}).json()
    project_id = int(project["id"])
    print(f"Created CVAT review project {project_id}: {PROJECT_NAME}")
    return project_id


def find_task(api: CvatApi, project_id: int, task_name: str) -> dict[str, Any] | None:
    tasks = api.list_all("/api/tasks", {"project_id": project_id, "search": task_name, "page_size": 100})
    matches = [task for task in tasks if task.get("name") == task_name and task.get("project_id") == project_id]
    if len(matches) > 1:
        raise RuntimeError(f"Found duplicate CVAT tasks named {task_name!r}")
    return matches[0] if matches else None


def wait_for_request(api: CvatApi, request_id: str, timeout_seconds: int = 3600) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        payload = api.request("GET", f"/api/requests/{request_id}").json()
        status = payload.get("status")
        if status == "finished":
            return
        if status == "failed":
            raise RuntimeError(f"CVAT background request failed: {payload.get('message', '')}")
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for CVAT request {request_id}")


def upload_video(api: CvatApi, task_id: int, video_path: Path, expected_frames: int) -> None:
    with video_path.open("rb") as stream:
        response = api.request(
            "POST",
            f"/api/tasks/{task_id}/data",
            data={"image_quality": "100", "use_zip_chunks": "false"},
            files={"client_files[0]": (video_path.name, stream, "video/mp4")},
        )
    wait_for_request(api, str(response.json()["rq_id"]))
    metadata = api.request("GET", f"/api/tasks/{task_id}/data/meta").json()
    actual_frames = int(metadata.get("size", -1))
    if actual_frames != expected_frames:
        raise RuntimeError(f"CVAT decoded {actual_frames} frames for task {task_id}; expected {expected_frames} source frames")
    print(f"Uploaded {video_path.name}: {actual_frames} source frames")


def xml_child(parent: ET.Element, tag: str, text: Any) -> ET.Element:
    element = ET.SubElement(parent, tag)
    element.text = str(text)
    return element


def build_annotations_xml(
    task_id: int,
    task_name: str,
    task_url: str,
    source_frame_count: int,
    sampled_frame_count: int,
    width: int,
    height: int,
    rows: list[dict[str, Any]],
    owner: str,
    jobs: list[dict[str, Any]],
) -> bytes:
    root = ET.Element("annotations")
    xml_child(root, "version", "1.1")
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    for tag, value in (
        ("id", task_id),
        ("name", task_name),
        ("size", source_frame_count),
        ("mode", "interpolation"),
        ("overlap", 0),
        ("bugtracker", ""),
        ("flipped", "False"),
        ("created", datetime.now(timezone.utc).isoformat()),
        ("updated", datetime.now(timezone.utc).isoformat()),
    ):
        xml_child(task, tag, value)

    labels = ET.SubElement(task, "labels")
    for label_name, config in zip(PROJECT_LABELS, PROJECT_LABEL_CONFIG):
        label = ET.SubElement(labels, "label")
        xml_child(label, "name", label_name)
        xml_child(label, "type", "any")
        attrs = ET.SubElement(label, "attributes")
        for item in config["attributes"]:
            attr = ET.SubElement(attrs, "attribute")
            xml_child(attr, "name", item["name"])
            xml_child(attr, "mutable", "True" if item["mutable"] else "False")
            xml_child(attr, "input_type", item["input_type"])
            xml_child(attr, "default_value", item["default_value"])
            xml_child(attr, "values", "\n".join(item["values"]))

    segments = ET.SubElement(task, "segments")
    for job in jobs:
        segment = ET.SubElement(segments, "segment")
        segment_id = int(job["id"])
        xml_child(segment, "id", segment_id)
        xml_child(segment, "start", int(job.get("start_frame", 0)))
        xml_child(segment, "stop", int(job.get("stop_frame", source_frame_count - 1)))
        xml_child(segment, "url", f"{task_url}/?id={segment_id}")
    owner_el = ET.SubElement(task, "owner")
    xml_child(owner_el, "username", owner)
    xml_child(owner_el, "email", "")
    size = ET.SubElement(task, "original_size")
    xml_child(size, "width", width)
    xml_child(size, "height", height)
    xml_child(meta, "dumped", datetime.now(timezone.utc).isoformat())

    grouped: dict[tuple[Any, ...], list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
    for frame_row in rows:
        sample_frame_idx = int(frame_row["frame_idx"])
        source_frame_idx = int(frame_row["source_frame_idx"])
        if sample_frame_idx < 0 or sample_frame_idx >= sampled_frame_count:
            raise RuntimeError(f"Proposal frame {sample_frame_idx} lies outside the {sampled_frame_count}-frame map")
        if source_frame_idx < 0 or source_frame_idx >= source_frame_count:
            raise RuntimeError(f"Mapped source frame {source_frame_idx} lies outside CVAT task size {source_frame_count}")
        for box_index, detection in enumerate(frame_row.get("detections", [])):
            label_name = detection.get("review_label") or RAW_TO_CVAT.get(detection.get("raw_class_name"))
            if label_name not in PROJECT_LABELS:
                continue
            tracker_id = detection.get("track_id")
            key = (label_name, tracker_id) if tracker_id is not None else (label_name, "untracked", sample_frame_idx, box_index)
            grouped[key].append((sample_frame_idx, source_frame_idx, detection))

    ordered_tracks = sorted(
        grouped.items(),
        key=lambda item: (min(sample for sample, _, _ in item[1]), str(item[0][0]), str(item[0][1:])),
    )
    for cvat_track_id, (key, observations) in enumerate(ordered_tracks):
        label_name = str(key[0])
        track = ET.SubElement(root, "track", {"id": str(cvat_track_id), "label": label_name, "source": "auto"})
        visible_by_sample: dict[int, tuple[int, dict[str, Any]]] = {}
        for sample_frame_idx, source_frame_idx, detection in observations:
            current = visible_by_sample.get(sample_frame_idx)
            if current is None or float(detection.get("confidence", 0.0)) > float(current[1].get("confidence", 0.0)):
                visible_by_sample[sample_frame_idx] = (source_frame_idx, detection)
        sorted_sample_frames = sorted(visible_by_sample)
        states: list[tuple[int, dict[str, Any], bool]] = []
        for position, sample_frame_idx in enumerate(sorted_sample_frames):
            source_frame_idx, detection = visible_by_sample[sample_frame_idx]
            states.append((source_frame_idx, detection, False))
            next_sample = sorted_sample_frames[position + 1] if position + 1 < len(sorted_sample_frames) else sampled_frame_count
            if next_sample > sample_frame_idx + 1 and source_frame_idx + 1 < source_frame_count:
                states.append((source_frame_idx + 1, detection, True))
            elif position + 1 == len(sorted_sample_frames) and sample_frame_idx + 1 < sampled_frame_count:
                if source_frame_idx + 1 < source_frame_count:
                    states.append((source_frame_idx + 1, detection, True))
        states.sort(key=lambda item: item[0])
        last_state_frame = -1
        for frame_idx, detection, outside in states:
            if frame_idx <= last_state_frame:
                continue
            last_state_frame = frame_idx
            x1, y1, x2, y2 = map(float, detection["bbox_xyxy"])
            box = ET.SubElement(
                track,
                "box",
                {
                    "frame": str(frame_idx),
                    "xtl": f"{x1:.3f}",
                    "ytl": f"{y1:.3f}",
                    "xbr": f"{x2:.3f}",
                    "ybr": f"{y2:.3f}",
                    "outside": "1" if outside else "0",
                    "occluded": "0",
                    "keyframe": "1",
                    "z_order": "0",
                },
            )
            ET.SubElement(box, "attribute", {"name": "review_status"}).text = "needs_review"
            if label_name == "person_candidate":
                ET.SubElement(box, "attribute", {"name": "uncertainty_reason"}).text = "class_ambiguous"
            elif label_name == "bicycle_out_of_scope":
                ET.SubElement(box, "attribute", {"name": "uncertainty_reason"}).text = "out_of_scope"
                ET.SubElement(box, "attribute", {"name": "ignore"}).text = "true"
            elif detection.get("high_recall_supplement"):
                ET.SubElement(box, "attribute", {"name": "uncertainty_reason"}).text = "other"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def task_annotation_count(api: CvatApi, task_id: int) -> int:
    payload = api.request("GET", f"/api/tasks/{task_id}/annotations").json()
    return sum(len(payload.get(key, [])) for key in ("tracks", "shapes", "tags"))


def import_annotations(
    api: CvatApi,
    task_id: int,
    task_name: str,
    xml_bytes: bytes,
    import_mode: str = "replace",
) -> None:
    with io.BytesIO(xml_bytes) as stream:
        response = api.request(
            "POST",
            f"/api/tasks/{task_id}/annotations",
            params={
                "format": "CVAT 1.1",
                "location": "local",
                "import_mode": import_mode,
            },
            files={"annotation_file": (f"{task_name}.xml", stream, "application/xml")},
        )
    payload = response.json() if response.content else {}
    request_id = payload.get("rq_id")
    if request_id:
        wait_for_request(api, str(request_id))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--username", default="campusflow_importer")
    parser.add_argument("--password", help="For automation only; prefer CVAT_REVIEW_PASSWORD environment variable")
    parser.add_argument("--video-id", action="append", help="Import selected videos; repeatable")
    parser.add_argument("--proposals-subdir", default="tracktrack_review_ready", help="Proposal folder under the run directory")
    parser.add_argument("--import-mode", choices=("replace", "append"), default="replace", help="Append keeps existing reviewer edits; replace is only for initial import")
    args = parser.parse_args()

    password = args.password or os.environ.get("CVAT_REVIEW_PASSWORD") or getpass.getpass("CVAT importer password: ")
    api = CvatApi(args.url, args.username, password)
    try:
        user = api.request("GET", "/api/users/self").json()
    except RuntimeError:
        # CVAT versions may use the profile endpoint instead.
        user = api.request("GET", "/api/auth/profile").json()
    username = str(user.get("username", args.username))

    project_dir = Path(__file__).resolve().parents[1]
    workspace_root = project_dir.parent
    run_root = project_dir / "predictions/draft_full_video_methods" / args.run_id
    proposals_root = run_root / args.proposals_subdir
    manifest = read_csv(project_dir / "data/manifest.csv")
    selected_ids = args.video_id or [row["video_id"] for row in manifest]
    known_ids = {row["video_id"] for row in manifest}
    if not set(selected_ids) <= known_ids:
        parser.error(f"Unknown video ids: {sorted(set(selected_ids) - known_ids)}")
    by_id = {row["video_id"]: row for row in manifest}
    project_id = ensure_project(api)

    for video_id in selected_ids:
        video = by_id[video_id]
        map_path = project_dir / "data/frame_mapping_sampled" / "candidate" / f"{video_id}.csv"
        mappings = read_csv(map_path)
        expected_sampled_frames = len(mappings)
        expected_source_frames = int(video["frame_count"])
        proposal_path = proposals_root / f"{video_id}.jsonl"
        if not proposal_path.is_file():
            raise RuntimeError(f"Review-ready proposals are missing: {proposal_path}")
        proposal_rows = [json.loads(line) for line in proposal_path.read_text(encoding="utf-8").splitlines() if line]
        if len(proposal_rows) != expected_sampled_frames:
            raise RuntimeError(f"Proposal frame count {len(proposal_rows)} != map count {expected_sampled_frames} for {video_id}")
        for proposal, mapping in zip(proposal_rows, mappings):
            if (
                int(proposal["frame_idx"]) != int(mapping["canonical_frame_index"])
                or int(proposal["source_frame_idx"]) != int(mapping["source_frame_idx"])
            ):
                raise RuntimeError(f"Proposal-to-source frame mapping mismatch in {video_id}")
        task_name = f"draft_{video_id}_tracktrack"
        task = find_task(api, project_id, task_name)
        if task is None:
            task = api.request(
                "POST",
                "/api/tasks",
                json={"name": task_name, "project_id": project_id, "overlap": 0, "segment_size": expected_source_frames},
            ).json()
            print(f"Created task {task['id']}: {task_name}")
        task_id = int(task["id"])
        if task.get("data") is None:
            video_path = workspace_root / Path(video["source_path"])
            if not video_path.is_file():
                raise RuntimeError(f"Source video is missing: {video_path}")
            upload_video(api, task_id, video_path, expected_source_frames)
        else:
            metadata = api.request("GET", f"/api/tasks/{task_id}/data/meta").json()
            actual_frames = int(metadata.get("size", -1))
            if actual_frames != expected_source_frames:
                raise RuntimeError(f"Existing CVAT task {task_name} has {actual_frames} source frames; expected {expected_source_frames}")
            print(f"Task data already ready: {task_name} ({actual_frames} source frames)")

        existing_annotations = task_annotation_count(api, task_id)
        if existing_annotations and args.import_mode == "replace":
            print(f"Preserving {existing_annotations} existing annotations in {task_name}; not replacing reviewer edits")
            continue
        if existing_annotations and args.import_mode == "append":
            print(f"Keeping {existing_annotations} existing annotations in {task_name}; appending the high-recall review candidates")

        jobs = api.list_all("/api/jobs", {"task_id": task_id, "page_size": 100})
        if not jobs:
            raise RuntimeError(f"CVAT has no annotation jobs for task {task_name}")
        annotation_xml = build_annotations_xml(
            task_id=task_id,
            task_name=task_name,
            task_url=args.url.rstrip("/"),
            source_frame_count=expected_source_frames,
            sampled_frame_count=expected_sampled_frames,
            width=int(video["width"]),
            height=int(video["height"]),
            rows=proposal_rows,
            owner=username,
            jobs=jobs,
        )
        import_annotations(api, task_id, task_name, annotation_xml, args.import_mode)
        print(f"Imported {task_name}: {len(annotation_xml):,} bytes of unverified track proposals ({args.import_mode}); {args.url}/tasks/{task_id}")

    print(f"CVAT review project: {args.url}/projects/{project_id}")
    print("All imported objects remain unverified candidates; do not export this project as Gold without human review.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (requests.RequestException, RuntimeError, TimeoutError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
