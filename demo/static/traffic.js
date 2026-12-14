"use strict";
{
  const vehicles = new Set(["motorcycle","car","bus","truck"]);
  const columns = 72, rows = 42, segmentSeconds = 5;
  const heatLayer = document.createElement("canvas");
  heatLayer.width = columns;
  heatLayer.height = rows;
  let previousHeat;
  let analysis, sourceTracks, currentInterval = -1;
  let sourceEvents, movements = [];
  let entryDefinition;
  const active = () => location.hash === "#traffic";
  const distance = (a,b) => Math.hypot(a.x-b.x,a.y-b.y);

  function analyzeTracks() {
    const histories = new Map();
    const heat = {presence:new Float32Array(columns*rows),stopped:new Float32Array(columns*rows)};
    const intervals = Array.from({length:Math.ceil(job.frames/job.fps/segmentSeconds)},() =>
      ({frames:0,vehicles:0,stopped:0}));
    const lookback = Math.round(job.fps*2), maxDeviation = .20;
    for (const row of tracks) {
      const frame = row.frame_idx, interval = intervals[Math.floor(frame/(job.fps*segmentSeconds))];
      interval.frames++;
      for (const box of row.detections) {
        if (!vehicles.has(box.class)) continue;
        interval.vehicles++;
        const [x,y,u,v] = box.xyxy;
        const point = {frame,x:(x+u)/2,y:v,h:Math.max(1,v-y)};
        const column = Math.max(0,Math.min(columns-1,Math.floor(point.x/video.videoWidth*columns)));
        const rowIndex = Math.max(0,Math.min(rows-1,Math.floor(point.y/video.videoHeight*rows)));
        const cell = rowIndex*columns+column;
        heat.presence[cell]++;
        if (!box.assigned) continue;
        const key = trackKey(box);
        if (!histories.has(key)) histories.set(key,[]);
        const trail = histories.get(key);
        const old = trail[trail.length-lookback];
        if (old && frame-old.frame === lookback &&
            trail.slice(-lookback).every(sample => distance(sample,point) <= Math.max(3,point.h*maxDeviation))) {
          interval.stopped++;
          heat.stopped[cell]++;
        }
        trail.push(point);
      }
    }
    return {histories,heat,intervals};
  }

  function classify(event) {
    const history = analysis.histories.get(event.category+":"+event.track_id);
    if (!history) return "unknown";
    const limit = job.fps*2;
    const before = history.filter(p => p.frame >= event.frame-limit && p.frame <= event.frame);
    const after = history.filter(p => p.frame >= event.frame && p.frame <= event.frame+limit);
    if (before.length < 4 || after.length < 4) return "unknown";
    const start = before[0], near = before.at(-1), far = after.at(-1), next = after[0];
    const ux = near.x-start.x, uy = near.y-start.y, vx = far.x-next.x, vy = far.y-next.y;
    if (Math.min(Math.hypot(ux,uy),Math.hypot(vx,vy)) < Math.max(5,near.h*.22)) return "unknown";
    const angle = Math.atan2(ux*vy-uy*vx,ux*vx+uy*vy)*180/Math.PI;
    if (Math.abs(angle) >= 140) return "uTurn";
    if (Math.abs(angle) <= 30) return "straight";
    return angle > 0 ? "right" : "left";
  }

  function renderMovements() {
    const container = el("trafficMovements");
    const head = document.createElement("thead"), body = document.createElement("tbody");
    const selected = el("trafficClass").value, entry = el("trafficEntry").value;
    const directions = ["negative_to_positive","positive_to_negative"];
    const fields = ["left","straight","right","uTurn","unknown"];
    const tr = head.insertRow();
    for (const title of ["Hướng","Tổng","Trái","Thẳng","Phải","Quay đầu","Chưa rõ"]) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = title; tr.append(th);
    }
    const ready = line && !el("export").disabled;
    for (const [index,direction] of directions.entries()) {
      const counts = Object.fromEntries(fields.map(key => [key,0]));
      for (const row of movements) {
        if (row.direction === direction && (selected === "all" || row.category === selected)) counts[row.turn]++;
      }
      const row = body.insertRow();
      const label = "Hướng "+(index+1)+(entry ? (entry === direction ? " · Vào" : " · Ra") : "");
      const total = fields.reduce((sum,key) => sum+counts[key],0);
      for (const value of [label,total,...fields.map(key => counts[key])]) {
        row.insertCell().textContent = !ready && typeof value === "number" ? "—" : value;
      }
    }
    container.replaceChildren(head,body);
    el("trafficMovementNote").textContent = !line ? "Đặt vạch cắt ngang lối ra/vào trong mục Điều phối." :
      !ready ? "Đang chờ kết quả đếm qua vạch." :
      !entry ? "Chọn hướng vào theo số 1 hoặc 2 trên video để đổi nhãn thành Vào/Ra." : "";
  }

  function metrics(interval) {
    const count = interval.vehicles / interval.frames, stopped = interval.stopped / interval.frames;
    const threshold = Math.max(2,Number(el("trafficThreshold").value) || 8);
    return {count,stopped,level:count < threshold ? "clear" : stopped >= 3 && stopped/count >= .45 ? "jam" : "busy"};
  }
  const labels = {clear:"Thông thoáng",busy:"Đông đúc",jam:"Nghi ùn tắc"};
  function renderTimeline() {
    const buttons = analysis.intervals.map((interval,index) => {
      const button = document.createElement("button");
      button.dataset.level = metrics(interval).level;
      button.textContent = clock(index*segmentSeconds);
      button.title = labels[button.dataset.level];
      button.onclick = () => { video.currentTime = index*segmentSeconds; };
      return button;
    });
    el("trafficPeriods").replaceChildren(...buttons);
    currentInterval = -1;
    updateInterval();
  }
  function updateInterval() {
    if (!analysis) return;
    const index = Math.min(analysis.intervals.length-1,Math.floor(video.currentTime/segmentSeconds));
    if (index === currentInterval) return;
    const buttons = el("trafficPeriods").children;
    buttons[currentInterval]?.removeAttribute("aria-current");
    buttons[index]?.setAttribute("aria-current","true");
    currentInterval = index;
    const {count,stopped,level} = metrics(analysis.intervals[index]);
    el("trafficState").textContent = labels[level];
    el("trafficVehicles").textContent = count.toFixed(1);
    el("trafficStopped").textContent = stopped.toFixed(1);
  }
  const palette = [[0,63,155,246],[.28,43,213,208],[.55,200,239,114],[.78,255,184,75],[1,255,84,70]];
  function makeHeatLayer(heat) {
    if (heat === previousHeat) return;
    previousHeat = heat;
    const layer = heatLayer.getContext("2d");
    const pixels = layer.createImageData(columns,rows);
    const values = Array.from(heat).filter(value => value > 0).sort((a,b) => a-b);
    const ceiling = values[Math.floor((values.length-1)*.97)] || 1;
    for (let i=0; i<heat.length; i++) {
      if (!heat[i]) continue;
      const strength = Math.min(1,Math.sqrt(heat[i]/ceiling));
      const high = palette.findIndex(stop => stop[0] >= strength);
      const [a,...from] = palette[Math.max(0,high-1)];
      const [b,...to] = palette[high];
      const part = b === a ? 0 : (strength-a)/(b-a);
      const offset = i*4;
      for (let channel=0; channel<3; channel++) pixels.data[offset+channel] = from[channel]+part*(to[channel]-from[channel]);
      pixels.data[offset+3] = Math.round((.15+.61*strength)*255);
    }
    layer.putImageData(pixels,0,0);
  }
  function renderHeat() {
    const graph = el("trafficHeat"), mode = el("heatMode").value;
    const shown = active() && Boolean(analysis && video.videoWidth) && mode !== "off";
    graph.classList.toggle("active",shown);
    el("trafficHeatLegend").hidden = mode === "off";
    if (!shown) return;
    const context = graph.getContext("2d");
    graph.width = 640;
    graph.height = Math.round(640*video.videoHeight/video.videoWidth);
    makeHeatLayer(analysis.heat[mode]);
    context.save();
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.filter = "blur(2px)";
    context.drawImage(heatLayer,0,0,graph.width,graph.height);
    context.restore();
  }
  function refresh() {
    if (!active()) { renderHeat(); return; }
    const ready = !!(job && tracks.length && video.videoWidth);
    el("trafficResults").hidden = !ready;
    el("trafficSource").textContent = job ? job.name+" · Kết quả trên video đã phân tích" : el("status").textContent;
    if (!ready) { analysis = null; sourceTracks = null; renderHeat(); return; }
    const definition = JSON.stringify([job.id,line]);
    if (entryDefinition !== definition) {
      entryDefinition = definition;
      el("trafficEntry").value = "";
    }
    if (sourceTracks !== tracks) {
      analysis = analyzeTracks();
      sourceTracks = tracks;
      sourceEvents = null;
      renderTimeline();
    }
    if (sourceEvents !== events) {
      sourceEvents = events;
      movements = events.filter(event => vehicles.has(event.category)).map(event => ({...event,turn:classify(event)}));
    }
    renderMovements();
    renderHeat();
  }
  for (const event of ["workspacechange","flowchange"]) document.addEventListener(event,refresh);
  video.addEventListener("loadeddata",refresh);
  video.addEventListener("timeupdate",() => { if (active()) updateInterval(); });
  el("trafficThreshold").oninput = () => { if (analysis) renderTimeline(); };
  el("trafficEntry").onchange = renderMovements;
  el("trafficClass").onchange = renderMovements;
  el("heatMode").onchange = renderHeat;
  el("trafficSampleSelect").onchange = el("trafficSample").onclick = async () => {
    const form = new FormData();
    const sample = el("trafficSampleSelect").value;
    if (!sample) return;
    form.set("sample",sample);
    const loaded = start(form);
    el("trafficSource").textContent = "Đang mở " + sample.toUpperCase() + "…";
    await loaded;
    refresh();
  };
  refresh();
}
