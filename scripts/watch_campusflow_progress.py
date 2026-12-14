"""Show live status of the exploratory CampusFlow run in a short Markdown log."""
import ctypes
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "reports/finetune_bdd_pilot"
STDOUT = OUT / "campusflow_exploratory_stdout.log"
STDERR = OUT / "campusflow_exploratory_stderr.log"
RUNS = ("a0", "b1", "b2")
VIETNAM = timezone(timedelta(hours=7))


def make_snapshot(alive, lines, plan):
    active = next((s.removeprefix("Starting ") for s in reversed(lines) if s.startswith("Starting ")), "")
    stage = "Đang chuẩn bị cấu hình"
    if active:
        inferred = [s for s in lines if s.startswith(active + " ")]
        tail = lines[lines.index("Starting " + active) + 1:]
        if tail and tail[-1].startswith("Scoring AP:"):
            stage = "Đang tính AP, nhóm " + tail[-1].split(":")[-1].strip()
        elif any(s.startswith("Scored operating points:") for s in tail):
            stage = "Đang chấm Precision, Recall và F1"
        elif inferred:
            stage = "Đang suy luận hoặc chuyển sang chấm điểm"
        else:
            stage = "Đang xác minh dữ liệu hoặc nạp model"
    final_dir = OUT / "candidate_selection"
    tables = ("campusflow_operating_comparison.csv", "campusflow_ap_comparison.csv")
    complete = all((final_dir / name).is_file() for name in tables)
    status = "Đang chạy" if alive else "Hoàn tất" if complete else "Dừng trước khi đủ kết quả"
    if not alive:
        stage = "Đã có bảng so sánh" if complete else "Xem stderr để kiểm tra nguyên nhân"
    rows = []
    total = 0
    writing = []
    for run in RUNS:
        folder = OUT / "campusflow_final_predictions" / f"{run}_960_exploratory"
        finished = {p.stem for p in folder.glob("*.jsonl")}
        partial = ", ".join(sorted(p.stem.upper() for p in folder.glob("*.partial")))
        if partial:
            writing.append(f"{run.upper()} đang suy luận {partial}")
    # During the overlap, generic scoring messages belong to the CPU task,
    # while partial files identify the GPU task directly.
        done = sum(v["frames"] for v in plan if v["video"] in finished)
        total += done
        rows.append(f"| {run.upper()} | {len(finished)}/{len(plan)} | {done:,} | {partial or '—'} |")
    if alive and writing:
        stage = ", ".join(writing)
        root = OUT / "campusflow_final_predictions"
        if (root / "b1_960_exploratory/timing.json").exists() and not (root / "b1_960_exploratory/average_precision.json").exists():
            stage += ". CPU đang chấm B1"
    frames = 3 * sum(v["frames"] for v in plan)
    stamp = datetime.now(VIETNAM).strftime("%d/%m/%Y %H:%M:%S")
    errors = STDERR.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    message = [
        "# Tiến độ chấm CampusFlow",
        "",
        f"Cập nhật tại Việt Nam: **{stamp}**. Trạng thái: **{status}**.",
        f"Bước hiện tại: **{stage}**." + (f" Lượt: `{active}`." if active else ""),
        f"Frame đã ghi xong theo video: **{total:,}/{frames:,} ({100*total/frames:.1f}%)**.",
        "Phần trăm chỉ tính suy luận. Tiến trình còn bước chấm metric sau khi ghi đủ frame.",
        "",
        "| Model | Video đã ghi xong | Frame đã ghi xong | Video đang ghi |",
        "|---|---:|---:|---|",
        *rows,
        "",
        "[Log chi tiết](campusflow_exploratory_stdout.log) · [Log lỗi](campusflow_exploratory_stderr.log)",
        "[Log chạy song song](campusflow_overlap_stdout.log) · [Log lỗi chạy song song](campusflow_overlap_stderr.log)",
    ]
    if errors and not alive and not complete:
        message.extend(["", "Lỗi cuối:", "", "```text", *errors[-5:], "```"])
    if complete:
        message.extend(["", *[f"- [{name}](candidate_selection/{name})" for name in tables]])
    return "\n".join(message) + "\n"


def main():
    pid = int((OUT / "campusflow_exploratory.pid").read_text())
    plan = json.loads((OUT / "campusflow_test_lock.json").read_text(encoding="utf-8"))["videos"]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle and ctypes.get_last_error() != 87:
        raise ctypes.WinError(ctypes.get_last_error())
    target = OUT / "CAMPUSFLOW_PROGRESS.md"
    temp = target.with_suffix(".tmp")
    try:
        while True:
            state = kernel.WaitForSingleObject(handle, 0) if handle else 0
            if state not in (0, 258):
                raise ctypes.WinError(ctypes.get_last_error())
            alive = state == 258
            lines = STDOUT.read_text(encoding="utf-8", errors="replace").splitlines()
            overlap = OUT / "campusflow_overlap_stdout.log"
            if overlap.is_file():
                lines.extend(overlap.read_text(encoding="utf-8", errors="replace").splitlines())
            temp.write_text(make_snapshot(alive, lines, plan), encoding="utf-8")
            temp.replace(target)
            if not alive:
                break
            time.sleep(10)
    finally:
        if handle:
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
