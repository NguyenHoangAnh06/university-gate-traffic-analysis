"""Upload image-only gold tracking tasks to the local CVAT instance."""
import argparse
import getpass
import hashlib
import json
from pathlib import Path

from cvat_setup_pilot import CvatApi, ensure_project, existing_task, wait_for_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="admin")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "reports/tracking"
    archive_dir = root / "gold_review_packages"
    manifest = json.loads((archive_dir / "manifest.json").read_bytes())
    for item in manifest.values():
        with (archive_dir / item["archive"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Archive checksum mismatch: {item['archive']}")
    if args.check_only:
        print(f"Verified {len(manifest)} archives")
        return
    base = "http://localhost:8080"
    api = CvatApi(base, args.username, getpass.getpass("CVAT password: "))
    project = ensure_project(api)
    jobs = []
    for segment, item in manifest.items():
        name = f"{segment}_benchmark_frames_gold"
        task = existing_task(api, project, name)
        if task is None:
            task = api.request("POST", "/api/tasks", json={
                "name": name, "project_id": project, "overlap": 0, "segment_size": item["images"]
            }).json()
        task_id = task["id"]
        if task.get("data") is None:
            archive = archive_dir / item["archive"]
            with archive.open("rb") as stream:
                request = api.request("POST", f"/api/tasks/{task_id}/data",
                                      data={"image_quality": "100", "sorting_method": "lexicographical"},
                                      files={"client_files[0]": (archive.name, stream, "application/zip")}).json()
            wait_for_request(api, request["rq_id"])
        metadata = api.request("GET", f"/api/tasks/{task_id}/data/meta").json()
        names = [Path(frame["name"]).name for frame in metadata["frames"]]
        if names != [f"{idx:06d}.jpg" for idx in range(item["images"])]:
            raise ValueError(f"Frame order mismatch for {name}")
        for job in api.list_all("/api/jobs", {"task_id": task_id}):
            jobs.append(dict(segment=segment, task=task_id, job=job["id"],
                             url=f"{base}/tasks/{task_id}/jobs/{job['id']}"))
    (root / "GOLD_CVAT_JOBS.json").write_text(json.dumps(jobs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
