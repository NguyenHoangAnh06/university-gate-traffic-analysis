#!/usr/bin/env python3
"""Create the blind CVAT project and upload the five prepared pilot clips."""

from __future__ import annotations

import argparse
import csv
import getpass
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

try:
    import requests
except ImportError as exc:  # pragma: no cover - environment-dependent message
    raise SystemExit("Install requests in the annotation environment before running this script.") from exc


PROJECT_NAME = "CampusFlow MOT - Gold pilot - blind"
CLASS_NAMES = ["pedestrian", "motorcycle", "car", "bus", "truck"]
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


class CvatApi:
    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.auth = (username, password)
        self.session.headers.update({"Accept": "application/vnd.cvat+json"})

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        response = self.session.request(
            method,
            f"{self.base_url}{path}",
            timeout=(15, 1200),
            **kwargs,
        )
        if not response.ok:
            detail = response.text[:2000]
            raise RuntimeError(f"CVAT API {method} {path} returned {response.status_code}: {detail}")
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
        raise RuntimeError(f"Found multiple CVAT projects named {PROJECT_NAME!r}; resolve duplicates first")
    if matches:
        project_id = int(matches[0]["id"])
        print(f"Using existing project {project_id}: {PROJECT_NAME}")
    else:
        labels = [{"name": name, "attributes": ATTRIBUTES} for name in CLASS_NAMES]
        created = api.request("POST", "/api/projects", json={"name": PROJECT_NAME, "labels": labels}).json()
        project_id = int(created["id"])
        print(f"Created project {project_id}: {PROJECT_NAME}")

    labels = api.list_all("/api/labels", {"project_id": project_id, "page_size": 100})
    labels.sort(key=lambda row: int(row["id"]))
    actual_names = [row.get("name") for row in labels]
    if actual_names != CLASS_NAMES:
        raise RuntimeError(f"Project labels do not match the required order: {actual_names!r}")
    for label in labels:
        actual_attributes = {item.get("name") for item in label.get("attributes", [])}
        required_attributes = {item["name"] for item in ATTRIBUTES}
        if actual_attributes != required_attributes:
            raise RuntimeError(f"Label {label['name']!r} has unexpected attributes: {actual_attributes!r}")
    return project_id


def existing_task(api: CvatApi, project_id: int, name: str) -> dict[str, Any] | None:
    tasks = api.list_all(
        "/api/tasks",
        {"project_id": project_id, "search": name, "page_size": 100},
    )
    matches = [item for item in tasks if item.get("name") == name and item.get("project_id") == project_id]
    if len(matches) > 1:
        raise RuntimeError(f"Found multiple tasks named {name!r} in project {project_id}")
    return matches[0] if matches else None


def wait_for_request(api: CvatApi, request_id: str, timeout_seconds: int = 1800) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = api.request("GET", f"/api/requests/{request_id}").json()
        status = response.get("status")
        if status == "finished":
            return
        if status == "failed":
            raise RuntimeError(f"CVAT background request failed: {response.get('message', '')}")
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for CVAT request {request_id}")


def upload_video(api: CvatApi, task_id: int, clip_path: Path) -> None:
    with clip_path.open("rb") as stream:
        response = api.request(
            "POST",
            f"/api/tasks/{task_id}/data",
            data={"image_quality": "100", "use_zip_chunks": "false"},
            files={"client_files[0]": (clip_path.name, stream, "video/mp4")},
        )
    request_id = str(response.json()["rq_id"])
    wait_for_request(api, request_id)
    metadata = api.request("GET", f"/api/tasks/{task_id}/data/meta").json()
    actual_size = int(metadata.get("size", -1))
    if actual_size != 250:
        raise RuntimeError(f"Task {task_id} has {actual_size} frames; expected 250")
    print(f"Uploaded {clip_path.name}: task {task_id}, {actual_size} frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080", help="CVAT base URL")
    parser.add_argument("--username", default="admin", help="CVAT username")
    parser.add_argument("--password", help="Avoid this option in shared terminals; otherwise the script prompts")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    index = read_csv(project_dir / "review/cvat_import/index.csv")
    if len(index) != 5:
        raise SystemExit(f"Expected five prepared pilot clips in the index; found {len(index)}")
    for row in index:
        clip_path = project_dir / row["clip_path"]
        if not clip_path.is_file():
            raise SystemExit(f"Pilot clip is missing: {clip_path}")
        if int(row["frame_count"]) != 250:
            raise SystemExit(f"Expected 250 frames for {row['segment_id']}, got {row['frame_count']}")

    password = args.password if args.password is not None else getpass.getpass("CVAT password: ")
    api = CvatApi(args.url, args.username, password)
    project_id = ensure_project(api)

    for row in index:
        segment_id = row["segment_id"]
        clip_path = project_dir / row["clip_path"]
        task = existing_task(api, project_id, segment_id)
        if task is None:
            task = api.request(
                "POST",
                "/api/tasks",
                json={"name": segment_id, "project_id": project_id, "overlap": 0, "segment_size": 250},
            ).json()
            print(f"Created task {task['id']}: {segment_id}")
        task_id = int(task["id"])
        if task.get("data") is None:
            upload_video(api, task_id, clip_path)
        else:
            metadata = api.request("GET", f"/api/tasks/{task_id}/data/meta").json()
            actual_size = int(metadata.get("size", -1))
            if actual_size != 250:
                raise RuntimeError(f"Existing task {segment_id} has {actual_size} frames; expected 250")
            print(f"Task already ready: {segment_id} ({task_id}, {actual_size} frames)")

    print(f"CVAT pilot is ready: {args.url}/projects/{project_id}")
    print("Annotate these tasks without model predictions; see review/cvat_import/README.md.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (requests.RequestException, RuntimeError, TimeoutError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
