"use strict";
const el = id => document.getElementById(id);
const video = el("video"), canvas = el("overlay"), ctx = canvas.getContext("2d");
const classes = [
  ["person", "Người đi bộ", "#a8ed90"], ["motorcycle", "Xe máy", "#f0bb67"],
  ["car", "Ô tô", "#77c7fe"], ["bus", "Xe buýt", "#c2a6ff"], ["truck", "Xe tải", "#fa8d82"]
];
let job, tracks = [], events = [], line, points = [], drawing = false, selected, generation = 0, eventRequest = 0;
let lastStatsCount = -1, lastStatsBin = -1;
let originalView = false, focusedTrack = null, lastObjectFrame = -1, occupancy = [];
let riderMode = true;
let preferSavedGateLine = false;
let gateKeyframes = [];
function activeGate(frame) {
  if (!gateKeyframes.length) return line;
  const next = gateKeyframes.findIndex(mark => mark.frame > frame);
  if (next <= 0) return gateKeyframes[next === 0 ? 0 : gateKeyframes.length-1].line;
  const a = gateKeyframes[next-1], b = gateKeyframes[next];
  const weight = (frame-a.frame)/(b.frame-a.frame);
  return a.line.map((value,i) => value+(b.line[i]-value)*weight);
}
function refreshGateJump() {
  const jump = el("gateJump");
  jump.hidden = !gateKeyframes.length;
  jump.replaceChildren(...gateKeyframes.map(({frame}) => new Option("Vạch · F" + frame, frame)));
}
el("gateJump").onchange = e => {
  video.pause();
  video.currentTime = Number(e.target.value) / job.fps;
};
const gateReportsReady = fetch("/static/gate_counts.json", {cache:"no-store"})
  .then(response => response.ok ? response.json() : {}).catch(() => ({}));
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const clock = seconds => [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(n => String(n).padStart(2, "0")).join(":");
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error("Yêu cầu thất bại (" + response.status + "). Kiểm tra video và thử lại.");
  return response;
}
async function start(form, existingId = null) {
  const token = ++generation;
  ++eventRequest;
  video.pause();
  video.removeAttribute("src");
  video.load();
  canvas.classList.remove("active", "drawing");
  el("placeholder").hidden = false;
  el("placeholder").textContent = form?.get("sample") ? "Đang mở " + form.get("sample").toUpperCase() + "…" : "Đang mở video…";
  for (const id of ["play", "seek", "draw", "reverse", "export", "mergeRiders"]) el(id).disabled = true;
  job = null; tracks = []; events = []; points = []; drawing = false; line = null; selected = null;
  gateKeyframes = []; refreshGateJump();
  document.dispatchEvent(new Event("flowchange"));
  focusedTrack = null; lastObjectFrame = -1; occupancy = [];
  renderObjects([]);
  renderOccupancy(0);
  el("hint").textContent = "";
  el("status").textContent = "Đang gửi yêu cầu…";
  renderStats();
  try {
    const id = existingId || (await (await api("/api/jobs", {method: "POST", body: form})).json()).id;
    while (token === generation) {
      const current = await (await api("/api/jobs/" + id)).json();
      if (token !== generation) return;
      el("status").textContent = current.total ? current.stage + " · " + current.done + "/" + current.total : current.stage;
      el("placeholder").textContent = current.stage === "Hoàn tất" ? "Đang tải hình ảnh và box…" : el("status").textContent;
      renderPipeline(current);
      if (current.error) throw new Error(current.error);
      if (current.stage === "Hoàn tất") {
        riderMode = el("mergeRiders").checked;
        const raw = await (await api("/api/jobs/" + id + "/tracks?riders=" + Number(riderMode))).text();
        if (token !== generation) return;
        tracks = raw.trim().split("\n").map(JSON.parse);
        job = current;
        updateOccupancy();
        const defaults = await gateReportsReady;
        if (token !== generation) return;
        let savedGate;
        try { savedGate = JSON.parse(localStorage.getItem("campusflow-school-crossings"))?.[current.sample]; }
        catch {}
        const gate = (preferSavedGateLine && savedGate) || defaults[current.sample];
        line = gate?.line || current.line;
        gateKeyframes = gate?.keyframes || []; refreshGateJump();
        el("source").textContent = current.name + " · " + current.frames + " frame @ 10 FPS · " +
          (current.sample ? "YOLO26x V2 + BoT-SORT, cache benchmark" : (current.device === "cpu" ? "YOLO26m 640" : "YOLO26x 1536") + " toàn ảnh + BoT-SORT");
        video.src = "/api/jobs/" + id + "/video";
        if (line) await count();
        else { renderStats(); document.dispatchEvent(new Event("flowchange")); }
        return;
      }
      await pause(1400);
    }
  } catch (error) {
    if (token === generation) el("placeholder").textContent = el("status").textContent = error.message;
  }
}
el("upload").addEventListener("submit", event => { event.preventDefault(); start(new FormData(event.currentTarget)); });
el("sample").onchange = el("openSample").onclick = () => {
  const sample = el("sample").value;
  if (!sample) return;
  const form = new FormData();
  form.set("sample", sample);
  start(form);
};
video.onloadedmetadata = () => {
  el("stage").style.aspectRatio = video.videoWidth + "/" + video.videoHeight;
  el("placeholder").hidden = true;
  canvas.classList.add("active");
  for (const id of ["play", "seek", "draw"]) el(id).disabled = false;
  el("seek").max = Math.max(0, (job.frames - 1) / job.fps);
  el("fullscreen").disabled = false;
  el("mergeRiders").disabled = false;
  video.playbackRate = Number(el("speed").value);
  paint();
  document.dispatchEvent(new Event("flowchange"));
};
video.onerror = () => {
  if (video.getAttribute("src")) {
    el("placeholder").hidden = false;
    el("placeholder").textContent = el("status").textContent = "Không mở được video. Bấm Mở mẫu để thử lại.";
  }
};
el("play").onclick = () => video.paused ? video.play().catch(error => { el("status").textContent = error.message; }) : video.pause();
video.onplay = () => { el("play").textContent = "Tạm dừng"; tick(); };
video.onpause = () => { el("play").textContent = "Phát"; paint(); };
video.onended = video.onpause;
video.onseeked = paint;
el("seek").oninput = () => { video.currentTime = Number(el("seek").value); };
el("speed").onchange = () => { video.playbackRate = Number(el("speed").value); };
el("fullscreen").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else el("stage").requestFullscreen().catch(error => { el("status").textContent = error.message; });
};
for (const [id, plain] of [["original",true],["tracked",false]]) el(id).onclick = () => {
  originalView = plain;
  el("original").setAttribute("aria-pressed", plain);
  el("tracked").setAttribute("aria-pressed", !plain);
  paint();
};
function tick() { paint(); if (!video.paused && !video.ended) requestAnimationFrame(tick); }
new ResizeObserver(paint).observe(el("stage"));
for (const id of ["showBoxes","showIds","showTrails"]) el(id).onchange = paint;
el("mergeRiders").onchange = async event => {
  const control = event.currentTarget, wanted = control.checked, previousJob = job;
  control.disabled = true;
  try {
    const raw = await (await api("/api/jobs/" + job.id + "/tracks?riders=" + Number(wanted))).text();
    if (job !== previousJob) return;
    tracks = raw.trim().split("\n").map(JSON.parse);
    riderMode = wanted;
    lastObjectFrame = -1;
    focusedTrack = null;
    updateOccupancy();
    paint();
    if (line) await count();
  } catch (error) {
    if (job === previousJob) {
      control.checked = riderMode;
      el("status").textContent = error.message;
    }
  } finally {
    if (job === previousJob) control.disabled = false;
  }
};
el("confidence").oninput = () => {
  el("confValue").value = Number(el("confidence").value).toLocaleString("vi-VN", {minimumFractionDigits:2});
  lastObjectFrame = -1;
  updateOccupancy();
  paint();
};
function visible(box) {
  return (!selected || box.class === selected) && box.conf >= Number(el("confidence").value);
}
function trackKey(box) { return box.class + ":" + box.track_id; }
function renderObjects(boxes) {
  el("detected").textContent = job ? boxes.length : "—";
  el("activeTracks").textContent = job ? boxes.filter(box => box.assigned).length : "—";
  el("unassigned").textContent = job ? boxes.filter(box => !box.assigned).length : "—";
  el("trackedObjects").replaceChildren(...[...boxes].sort((a,b) => b.conf - a.conf).map(box => {
    const tr = document.createElement("tr"), [,label,color] = classes.find(row => row[0] === box.class);
    const cell = tr.insertCell(), dot = document.createElement("span");
    dot.className = "dot"; dot.style.backgroundColor = color;
    cell.append(dot, label + (box.rider_ids ? " +" + box.rider_ids.length + " người" : ""));
    const idCell = tr.insertCell();
    if (box.assigned) {
      const control = document.createElement("button");
      const key = trackKey(box);
      control.textContent = box.track_id;
      control.setAttribute("aria-label", label + " ID " + box.track_id);
      tr.setAttribute("aria-selected", focusedTrack === key);
      control.onclick = () => { focusedTrack = focusedTrack === key ? null : key; lastObjectFrame = -1; paint(); };
      idCell.append(control);
    } else idCell.textContent = "—";
    tr.insertCell().textContent = box.conf.toFixed(2);
    return tr;
  }));
}
function updateOccupancy() { occupancy = tracks.map(row => row.detections.filter(visible).length); }
function renderOccupancy(frame) {
  const graph = el("occupancy");
  if (!graph.clientWidth) return;
  const w = graph.clientWidth, h = graph.clientHeight;
  if (graph.width !== w || graph.height !== h) { graph.width = w; graph.height = h; }
  const g = graph.getContext("2d");
  g.clearRect(0,0,w,h);
  if (!occupancy.length) { el("occupancyLabel").textContent = ""; return; }
  const peak = occupancy.reduce((a,b) => Math.max(a,b),1);
  const x = i => 28 + (w-42)*i/Math.max(1,occupancy.length-1);
  const y = n => h-24-(h-36)*n/peak;
  g.font = "11px system-ui"; g.fillStyle = "#a9bac1";
  g.fillText(String(peak),3,15); g.fillText("0",12,h-22);
  const delta = Math.max(1,Math.ceil(occupancy.length/w));
  g.strokeStyle = "#a8ed90"; g.beginPath(); g.moveTo(x(0),y(occupancy[0]));
  for (let i=delta; i<=frame; i+=delta) g.lineTo(x(i),y(occupancy[i]));
  g.lineTo(x(frame),y(occupancy[frame]));
  g.stroke();
  g.strokeStyle="#738993"; g.beginPath(); g.moveTo(x(frame),5); g.lineTo(x(frame),h-22); g.stroke();
  g.fillText("00:00",28,h-5); g.fillText(clock(occupancy.length/job.fps),Math.max(28,w-44),h-5);
  el("occupancyLabel").textContent = occupancy[frame] + " box · " + clock(frame/job.fps);
}
function renderPipeline(current) {
  const stage = current.stage;
  const index = stage.includes("phát hiện") || stage.includes("YOLO") ? 1 :
                stage.includes("BoT-SORT") ? 2 : stage === "Hoàn tất" ? 3 : 0;
  [...el("pipeline").children].forEach((item,i) => item.dataset.active = i === index);
  el("performance").textContent = current.sample ? "Mẫu dùng kết quả benchmark đã lưu · Video 10 FPS" :
    "Thiết bị xử lý " + (current.device === "cpu" ? "CPU" : "GPU") + " · Video 10 FPS";
}
function paint() {
  if (!job || !video.videoWidth) return;
  const width = video.videoWidth, height = video.videoHeight;
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  ctx.clearRect(0, 0, width, height);
  const frame = Math.min(tracks.length - 1, Math.floor(video.currentTime * job.fps + 0.001));
  if (gateKeyframes.length) el("gateJump").selectedIndex = gateKeyframes.findLastIndex(m => m.frame <= frame);
  el("time").textContent = clock(video.currentTime) + " / " + clock(video.duration);
  el("seek").value = video.currentTime;
  renderStats(false);
  const detections = tracks[frame].detections.filter(visible);
  if (frame !== lastObjectFrame) {
    renderObjects(detections);
    lastObjectFrame = frame;
    el("frameNumber").textContent = "Frame " + frame;
  }
  renderOccupancy(frame);
  ctx.font = "bold " + Math.max(13, Math.round(width / 110)) + "px system-ui";
  if (!originalView && el("showTrails").checked) for (const box of detections) {
    if (!box.assigned || (focusedTrack && trackKey(box) !== focusedTrack)) continue;
    const key = trackKey(box);
    ctx.strokeStyle = classes.find(row => row[0] === box.class)[2]; ctx.lineWidth = 3;
    ctx.beginPath();
    let preceding = false;
    for (let i = Math.max(0,frame-29); i <= frame; i++) {
      const previous = tracks[i].detections.find(candidate => candidate.assigned && trackKey(candidate) === key);
      if (!previous) { preceding = false; continue; }
      const [left,,right,bottom] = previous.xyxy;
      const center = (left+right)/2;
      if (preceding) ctx.lineTo(center,bottom); else ctx.moveTo(center,bottom);
      preceding = true;
    }
    ctx.stroke();
  }
  if (!originalView && (el("showBoxes").checked || el("showIds").checked)) for (const box of detections) {
    const category = classes.find(row => row[0] === box.class);
    const [x,y,u,v] = box.display_xyxy || box.xyxy;
    ctx.strokeStyle = category[2]; ctx.lineWidth = focusedTrack === trackKey(box) ? 5 : 2;
    if (el("showBoxes").checked) ctx.strokeRect(x,y,u-x,v-y);
    const name = category[1] + (box.rider_ids ? " +" + box.rider_ids.length + " người" : "");
    const label = el("showIds").checked ? name + " · " + (box.assigned ? box.track_id : "chưa gán") : name;
    const labelY = Math.max(0, y - 22);
    ctx.fillStyle = category[2]; ctx.fillRect(x,labelY,ctx.measureText(label).width + 9,22);
    ctx.fillStyle = "#111b20"; ctx.fillText(label,x+4,labelY+16);
  }
  if (line && (!originalView || drawing)) {
    const [x,y,u,v] = activeGate(frame), length = Math.hypot(u-x,v-y);
    ctx.strokeStyle = "#fff"; ctx.fillStyle = "#fff"; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(u,v); ctx.stroke();
    const cx = (x+u)/2, cy = (y+v)/2, nx = (y-v)/length*32, ny = (u-x)/length*32;
    ctx.fillText("1",cx+nx,cy+ny); ctx.fillText("2",cx-nx,cy-ny);
  }
  for (const [x,y] of points) { ctx.fillStyle = "#a8ed90"; ctx.beginPath(); ctx.arc(x,y,7,0,Math.PI*2); ctx.fill(); }
}
el("draw").onclick = () => {
  video.pause(); drawing = !drawing; points = [];
  canvas.classList.toggle("drawing", drawing); el("hint").textContent = drawing ? "Bấm hai điểm trên video" : "";
  paint();
};
canvas.onclick = event => {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width/canvas.width,rect.height/canvas.height);
  const x = (event.clientX-rect.left-(rect.width-canvas.width*scale)/2)/scale;
  const y = (event.clientY-rect.top-(rect.height-canvas.height*scale)/2)/scale;
  if (x < 0 || x > canvas.width || y < 0 || y > canvas.height) return;
  points.push([x,y]);
  document.dispatchEvent(new Event("flowpoint"));
  if (points.length === 2) {
    if (Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) < 5) {
      points.pop(); el("hint").textContent = "Chọn điểm thứ hai xa hơn."; return;
    }
    line = points.flat(); gateKeyframes = []; refreshGateJump(); points = []; drawing = false; canvas.classList.remove("drawing");
    el("hint").textContent = ""; count();
  }
  paint();
};
el("reverse").onclick = () => {
  const reverse = ([x,y,u,v]) => [u,v,x,y];
  line = reverse(line);
  gateKeyframes = gateKeyframes.map(mark => ({...mark,line:reverse(mark.line)}));
  paint();
  count();
};
async function count() {
  const token = ++eventRequest;
  el("export").disabled = true;
  events = [];
  renderStats();
  document.dispatchEvent(new Event("flowchange"));
  el("status").textContent = "Đang đếm qua vạch…";
  try {
    const rows = await (await api("/api/jobs/" + job.id + "/events", {
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({line,keyframes:gateKeyframes,riders:riderMode})
    })).json();
    if (token !== eventRequest) return;
    events = rows;
    el("status").textContent = "Hoàn tất · " + job.name;
    el("reverse").disabled = el("export").disabled = false;
    renderStats();
    document.dispatchEvent(new Event("flowchange"));
  } catch (error) {
    if (token === eventRequest) {
      el("status").textContent = error.message;
      document.dispatchEvent(new Event("flowchange"));
    }
  }
}
function renderStats(force = true) {
  const timestamp = video.currentTime || 0;
  const interval = Number(el("interval").value);
  const currentBin = Math.floor(timestamp / interval);
  let lo = 0, hi = events.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (events[mid].frame / job.fps <= timestamp) lo = mid + 1;
    else hi = mid;
  }
  if (!force && lo === lastStatsCount && currentBin === lastStatsBin) return;
  lastStatsCount = lo;
  lastStatsBin = currentBin;
  const elapsedEvents = events.slice(0, lo);
  el("total").textContent = line ? lo : "—";
  el("classes").replaceChildren(...classes.map(([key,label,color]) => {
    const tr = document.createElement("tr"), cell = tr.insertCell(), button = document.createElement("button");
    const dot = document.createElement("span"); dot.className = "dot"; dot.style.backgroundColor = color;
    button.append(dot, label); button.setAttribute("aria-pressed", selected === key);
    button.onclick = () => { selected = selected === key ? null : key; focusedTrack = null;
      lastObjectFrame = -1; updateOccupancy(); renderStats(); paint(); };
    cell.append(button);
    const filtered = elapsedEvents.filter(row => row.category === key);
    const first = filtered.filter(row => row.direction === "negative_to_positive").length;
    for (const value of [first,filtered.length-first,filtered.length]) tr.insertCell().textContent = line ? value : "—";
    return tr;
  }));
  const chart = el("chart"); chart.replaceChildren();
  if (!job || !line) { chart.textContent = "Vẽ vạch đếm để xem biểu đồ."; return; }
  const size = interval;
  const bins = Array.from({length: Math.ceil(job.frames / job.fps / size)}, () => Object.fromEntries(classes.map(([key]) => [key,0])));
  for (const row of elapsedEvents) {
    const bin = Math.min(bins.length - 1, Math.floor(row.frame / job.fps / size));
    if (bin >= 0 && (!selected || row.category === selected)) bins[bin][row.category]++;
  }
  const peak = Math.max(1, ...bins.map(bin => Object.values(bin).reduce((a,b) => a+b,0)));
  bins.forEach((bin,index) => {
    const wrapper = document.createElement("div"), column = document.createElement("div"), axis = document.createElement("div");
    wrapper.className = "bin"; column.className = "column"; axis.className = "axis"; axis.textContent = clock(index * size);
    if (index === currentBin) axis.setAttribute("aria-current", "true");
    column.title = classes.map(([key,label]) => label + ": " + bin[key]).join("\n");
    for (const [key,,color] of classes) {
      const block = document.createElement("div"); block.className = "segment";
      block.style.height = 100 * bin[key] / peak + "%"; block.style.backgroundColor = color; column.append(block);
    }
    wrapper.append(column,axis); chart.append(wrapper);
  });
}
el("interval").onchange = renderStats;
el("export").onclick = () => {
  const csv = ["class,track_id,direction,time_s,frame,x,y", ...events.map(row =>
    [row.category,row.track_id,row.direction,(row.frame/job.fps).toFixed(3),row.frame,row.x,row.y].join(","))].join("\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], {type:"text/csv"})); link.download = job.id + "-events.csv"; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
renderStats();
