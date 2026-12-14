"use strict";
{
  const names = {
    botsort:"BoT-SORT · buffer 30", botsort60:"BoT-SORT · buffer 60", iou:"IoU + Hungarian + vận tốc",
    bytetrack:"ByteTrack", bytetrack_motion:"ByteTrack + nối offline", ocsort:"OC-SORT", tracktrack:"TrackTrack"
  };
  const classNames = Object.fromEntries(classes.map(([key,label]) => [key,label]));
  const pages = ["overview","tracking","operations","traffic","schools","evaluation","comparison","settings"];
  const schools = {hust:"HUST",neu:"NEU",huce:"HUCE",vutm:"VUTM"};
  const number = new Intl.NumberFormat("vi-VN");
  const percent = new Intl.NumberFormat("vi-VN",{style:"percent",minimumFractionDigits:2,maximumFractionDigits:2});
  const pct = value => valid(value) ? percent.format(Number(value)) : "—";
  const integer = value => valid(value) ? number.format(Number(value)) : "—";
  const valid = value => value != null && value !== "" && Number.isFinite(Number(value));
  const detectionFields = [["precision","Precision"],["recall","Recall"],["f1","Micro F1"]];
  const trackingFields = [["IDF1","IDF1"],["HOTA","HOTA"],["AssA","AssA"],["MOTA","MOTA"],["IDSW","Đổi ID"]];
  const decimal = new Intl.NumberFormat("vi-VN",{maximumFractionDigits:2,minimumFractionDigits:2});
  const fieldValue = (key,value) => key === "fps" ? (valid(value) ? decimal.format(Number(value)) : "—") :
    key === "IDSW" ? integer(value) : pct(value);
  let data, pending, evaluationCsv;
  let flowFilter = "vehicles", previewEnd = null;
  const flowStorage = "campusflow-school-crossings";
  let savedFlows = {};
  let defaultFlows = {};
  try { savedFlows = JSON.parse(localStorage.getItem(flowStorage)) || {}; } catch {}

  function cards(target, entries) {
    el(target).replaceChildren(...entries.map(([label,value]) => {
      const card = document.createElement("div"), heading = document.createElement("small"), metric = document.createElement("strong");
      heading.textContent = label; metric.textContent = value; card.append(heading,metric);
      return card;
    }));
  }
  function table(target, headings, rows) {
    const head = document.createElement("thead"), body = document.createElement("tbody");
    const top = head.insertRow();
    for (const heading of headings) {
      const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = heading; top.append(cell);
    }
    for (const values of rows) {
      const row = body.insertRow();
      for (const value of values) row.insertCell().textContent = value;
    }
    el(target).replaceChildren(head,body);
  }
  async function benchmark() {
    if (data) return data;
    pending ||= fetch("/api/benchmark").then(res => {
      if (!res.ok) throw new Error("Không đọc được báo cáo benchmark");
      return res.json();
    }).then(result => data = result).catch(error => { pending = null; throw error; });
    return pending;
  }
  function navigate() {
    const requested = location.hash.slice(1);
    const page = pages.includes(requested) ? requested : "tracking";
    for (const name of pages) {
      el(name+"-page").hidden = name !== page;
      const link = document.querySelector('.navigation a[href="#'+name+'"]');
      if (name === page) link.setAttribute("aria-current","page");
      else link.removeAttribute("aria-current");
    }
    video.pause();
    if (page !== "operations") previewEnd = null;
    if (["operations","tracking","traffic"].includes(page)) {
      const host = el({operations:"operationsPlayer",tracking:"trackingPlayer",traffic:"trafficPlayer"}[page]);
      const player = el("videoPlayer");
      if (player.parentElement !== host) {
        const time = video.currentTime;
        if (host.moveBefore) host.moveBefore(player,null);
        else {
          host.append(player);
          if (video.readyState >= 1) video.currentTime = time;
        }
      }
    }
    if (page === "tracking") requestAnimationFrame(paint);
    if (page === "operations") operations();
    if (page === "schools") schoolFlow();
    document.dispatchEvent(new Event("workspacechange"));
    if (page === "overview") {
      fetch("/api/session").then(res => res.ok ? res.json() : []).then(renderJobs).catch(() => renderJobs([]));
    }
    if (["overview","evaluation","comparison","schools"].includes(page)) benchmark().then(() => {
      if (page === "overview") overview();
      if (page === "evaluation") evaluation();
      if (page === "comparison") comparison();
      if (page === "schools") schoolStats();
    }).catch(error => { el("status").textContent = error.message; });
  }
  function playInterval(row) {
    el("tracked").click();
    previewEnd = row.end;
    video.currentTime = row.start;
    el("operationsPreviewLabel").textContent = "Đang xem " + clock(row.start) + "–" + clock(row.end);
    video.play().catch(() => {
      el("operationsPreviewLabel").textContent = "Bấm Phát trên video để xem đoạn đã chọn.";
    });
  }
  video.addEventListener("timeupdate", () => {
    if (previewEnd !== null && video.currentTime >= previewEnd) {
      previewEnd = null;
      video.pause();
    }
  });
  function operations() {
    el("operationsDetail").hidden = true;
    el("operationsReview").hidden = !job;
    el("operationsDraw").disabled = !job || el("draw").disabled;
    el("reviewPeak").hidden = true;
    const save = el("saveSchoolFlow");
    save.disabled = !job?.sample || !line || el("export").disabled;
    el("saveSchoolFlowStatus").textContent = job?.sample ? "" : "Chọn clip mẫu có trường CampusFlow để lưu.";
    if (job?.sample && savedFlows[job.sample] &&
        JSON.stringify(savedFlows[job.sample].line) === JSON.stringify(line) &&
        savedFlows[job.sample].riders === riderMode) {
      el("saveSchoolFlowStatus").textContent = "Đã lưu clip này.";
    }
    el("operationsMetrics").replaceChildren();
    const message = el("operationsMessage");
    el("operationsSource").textContent = job ? job.name + (defaultFlows[job.sample]?.location &&
      JSON.stringify(line) === JSON.stringify(defaultFlows[job.sample].line) ? " · " + defaultFlows[job.sample].location : "") : "Báo cáo theo video";
    if (!job || !line || el("export").disabled) {
      message.textContent = !job ? "Mở mẫu hoặc dùng một video đã phân tích trong mục Video tracking." :
        !line ? "Clip này chưa có vạch. Bấm Vẽ vạch đếm rồi chọn hai điểm trên video." :
        el("status").textContent;
      return;
    }
    const seconds = job.frames / job.fps;
    const minutes = Array.from({length:Math.ceil(seconds/60)},(_,i) => ({
      start:i*60,end:Math.min((i+1)*60,seconds),first:0,second:0
    }));
    const vehicles = flowFilter === "vehicles";
    for (const event of events) {
      if (vehicles && event.category === "person") continue;
      const bucket = minutes[Math.min(minutes.length-1,Math.floor(event.frame/job.fps/60))];
      bucket[event.direction === "negative_to_positive" ? "first" : "second"]++;
    }
    const totals = minutes.map(row => row.first+row.second);
    const full = minutes.filter(row => row.end-row.start === 60);
    const comparable = full.length ? full : minutes;
    const peak = comparable.reduce((best,row) => row.first+row.second > best.first+best.second ? row : best);
    const peakCount = peak.first+peak.second;
    const direction = peak.first === peak.second ? "Hai hướng ngang nhau" : peak.first > peak.second ? "Hướng 1" : "Hướng 2";
    const period = row => clock(row.start) + "–" + clock(row.end);
    cards("operationsMetrics",[
      ["Tổng lượt trong clip",integer(totals.reduce((a,b) => a+b,0))],
      [full.length ? "Phút đông nhất" : "Khoảng quan sát",peakCount ? period(peak) : "—"],
      ["Lượt trong khoảng này",integer(peakCount)]
    ]);
    message.textContent = peakCount
      ? "Ưu tiên xem lại " + period(peak) + (peak.first === peak.second ? " ở cả hai hướng." :
        ", tập trung " + direction.toLowerCase() + " (" + Math.max(peak.first,peak.second) + "/" + peakCount + " lượt).")
      : "Chưa ghi nhận lượt qua vạch trong các khoảng dùng để so sánh.";
    const best = el("reviewPeak");
    best.hidden = !peakCount;
    best.onclick = () => playInterval(peak);
    table("operationsTable",["Khoảng video","Hướng 1","Hướng 2","Tổng lượt","Xem lại"],minutes.map((row,i) =>
      [period(row)+(row.end-row.start < 60 ? " · đoạn ngắn" : ""),row.first,row.second,totals[i],""]));
    for (const [i,tr] of [...el("operationsTable").tBodies[0].rows].entries()) {
      const button = document.createElement("button");
      button.className = "secondary"; button.textContent = "Xem đoạn";
      button.setAttribute("aria-label","Xem đoạn " + period(minutes[i]));
      button.onclick = () => playInterval(minutes[i]);
      tr.lastElementChild.append(button);
      if (minutes[i] === peak && peakCount) tr.classList.add("peak-row");
    }
    el("operationsDetail").hidden = false;
  }
  function schoolFlow() {
    const condition = el("schoolLighting").value;
    const category = el("schoolFlowClass").value;
    const lighting = new Map((data?.clips || []).map(clip => [clip.video,clip.lighting]));
    const useSaved = el("schoolFlowSource").value === "saved";
    const entries = Object.entries(useSaved ? savedFlows : defaultFlows).filter(([clip]) =>
      condition === "all" || lighting.get(clip) === condition);
    const rows = Object.entries(schools).map(([key,label]) => {
      const matches = entries.filter(([clip]) => clip.startsWith(key+"_"));
      let crossings = 0, seconds = 0, boxes = 0;
      for (const [,saved] of matches) {
        seconds += saved.seconds;
        boxes += saved.raw_boxes || 0;
        crossings += category === "vehicles" ? classes.reduce((sum,[type]) =>
          sum + (type === "person" ? 0 : saved.counts[type] || 0),0) : saved.counts[category] || 0;
      }
      return {label, samples:matches.map(([clip]) => clip), clips:matches.length, seconds, crossings, boxes};
    });
    const compared = rows.filter(row => row.clips).length;
    el("schoolFlowStatus").textContent = compared < 2
      ? "Đã có dữ liệu " + compared + "/4 trường trong bộ lọc này. Lưu clip của ít nhất hai trường để đối chiếu."
      : "Đang hiển thị " + compared + "/4 trường có clip đã lưu trong bộ lọc này.";
    table("schoolFlowTable",["Trường","Clip","Thời lượng","Box gốc","Tổng lượt","Lượt/phút","Kiểm tra vạch"],
      rows.map(row => row.clips ? [row.label,row.clips,clock(row.seconds),useSaved ? "—" : integer(row.boxes),
        integer(row.crossings),decimal.format(row.crossings*60/row.seconds),""] :
        [row.label,"Chưa có","—","—","—","—","—"]));
    for (const [index,row] of [...el("schoolFlowTable").tBodies[0].rows].entries()) {
      for (const clip of rows[index].samples) {
        const link = document.createElement("a");
        link.href = "#operations";
        link.textContent = clip.toUpperCase();
        link.onclick = () => {
          el("operationsSampleSelect").value = clip;
          openOperationsSample(useSaved);
        };
        row.lastElementChild.append(link," ");
      }
    }
  }
  function schoolStats() {
    if (!data) return;
    schoolFlow();
    const condition = el("schoolLighting").value;
    const clips = data.clips.filter(clip => condition === "all" || clip.lighting === condition);
    const clipScores = new Map(data.tracking_clips.filter(row => row.method === "botsort").map(row => [row.clip,row]));
    const rows = Object.entries(schools).flatMap(([key,name]) => {
      const list = clips.filter(clip => clip.video.startsWith(key+"_"));
      if (!list.length) return [];
      const totals = {frames:0,vehicles:0,motos:0,tp:0,fp:0,fn:0,idtp:0,idfp:0,idfn:0};
      for (const clip of list) {
        totals.frames += clip.frames;
        for (const cls of clip.per_class) {
          if (cls.detection_class === "person") continue;
          totals.vehicles += cls.tp+cls.fp;
          if (cls.detection_class === "motorcycle") totals.motos += cls.tp+cls.fp;
        }
        for (const metric of ["tp","fp","fn"]) totals[metric] += clip.metrics[metric];
        const tracking = clipScores.get(clip.video);
        for (const metric of ["IDTP","IDFP","IDFN"]) totals[metric.toLowerCase()] += Number(tracking[metric]);
      }
      return [{
        name, clips:list.length, density:totals.vehicles/totals.frames, duration:totals.frames/10,
        motoShare:totals.vehicles ? totals.motos/totals.vehicles : null,
        recall:totals.tp/(totals.tp+totals.fn), f1:2*totals.tp/(2*totals.tp+totals.fp+totals.fn),
        idf1:2*totals.idtp/(2*totals.idtp+totals.idfp+totals.idfn)
      }];
    }).sort((a,b) => b.density-a.density);
    const first = rows[0], mostMotos = [...rows].sort((a,b) => b.motoShare-a.motoShare)[0];
    const lowestRecall = [...rows].sort((a,b) => a.recall-b.recall)[0];
    cards("schoolInsights",[
      ["Nhiều box xe/frame nhất",first.name+" · "+decimal.format(first.density)],
      ["Tỷ trọng box xe máy cao nhất",mostMotos.name+" · "+pct(mostMotos.motoShare)],
      ["Nên ưu tiên soát box bỏ sót · recall thấp nhất",lowestRecall.name+" · "+pct(lowestRecall.recall)]
    ]);
    const graph = el("schoolChart");
    graph.replaceChildren(...rows.map(row => {
      const item = document.createElement("div"), label = document.createElement("span"), value = document.createElement("span");
      const track = document.createElement("div"), fill = document.createElement("div");
      item.className = "rank-row"; label.textContent = row.name;
      track.className = "rank-track"; fill.className = "rank-fill";
      fill.style.width = 100*row.density/Math.max(1,first.density)+"%";
      value.textContent = decimal.format(row.density); track.append(fill); item.append(label,track,value);
      return item;
    }));
    table("schoolTable",["Trường","Clip","Thời lượng","Box xe/frame","Tỷ trọng box xe máy","Recall","Micro F1","IDF1"],
      rows.map(row => [row.name,row.clips,clock(row.duration),decimal.format(row.density),pct(row.motoShare),pct(row.recall),pct(row.f1),pct(row.idf1)]));
  }
  function overview() {
    cards("overviewMetrics", [
      ["Clip benchmark",integer(data.clips.length)],["Frame benchmark",integer(data.clips.reduce((n,row) => n+row.frames,0))],
      ["YOLO26x · Micro F1",pct(data.detector.all.f1)],["BoT-SORT · IDF1",pct(data.tracker_methods.botsort.IDF1)],
      ["BoT-SORT · HOTA",pct(data.tracker_methods.botsort.HOTA)]
    ]);
  }
  function renderJobs(items) {
    if (!items.length) { el("recentJobs").textContent = "Chưa có lượt phân tích trong phiên máy chủ này."; return; }
    el("recentJobs").replaceChildren(...items.map(item => {
      const row = document.createElement("div"), name = document.createElement("span"), status = document.createElement("small");
      row.className = "session-item"; name.textContent = item.name;
      status.textContent = item.stage + (item.frames ? " · " + number.format(item.frames) + " frame" : "");
      row.append(name,status);
      if (item.frames || item.id === job?.id) {
        const link = document.createElement("a");
        link.href = "#tracking"; link.textContent = "Xem";
        link.onclick = () => { if (item.id !== job?.id) start(null,item.id); };
        row.append(link);
      }
      return row;
    }));
  }
  function evaluation() {
    const tracking = el("evaluationTask").value === "track", group = el("evaluationGroup").value;
    el("evaluationTrackerLabel").hidden = !tracking;
    const tracker = el("evaluationTracker");
    if (!tracker.options.length) {
      tracker.replaceChildren(...[...new Set(data.tracking_classes.map(r => r.method))]
        .map(key => new Option(names[key] || key,key)));
      tracker.value = "botsort";
    }
    const summary = tracking ? data.tracker_methods[tracker.value] : data.detector.all;
    const apLabels = group === "class" ? [["ap50","AP50"],["ap50_95","AP50–95"]] :
      [["map50","mAP50"],["map50_95","mAP50–95"]];
    const fpsField = ["fps", tracking ? "FPS tracker từ cache" : "FPS bước V2"];
    const summaryFields = tracking ? [...trackingFields,fpsField] :
      [...detectionFields,["map50","mAP50"],["map50_95","mAP50–95"],fpsField];
    const tiles = summaryFields.map(([key,label]) => [label,fieldValue(key,summary[key])]);
    if (valid(data.end_to_end?.fps)) tiles.push(["FPS toàn pipeline",fieldValue("fps",data.end_to_end.fps)]);
    cards("evaluationMetrics", tiles);
    const fields = tracking ? [...trackingFields] : [...detectionFields,...apLabels];
    if (group === "clip") fields.push(fpsField);
    let list;
    if (tracking) {
      list = (group === "class" ? data.tracking_classes : data.tracking_clips)
        .filter(row => row.method === tracker.value)
        .map(row => [group === "class" ? classNames[row.class] || row.class : row.clip.toUpperCase(),row]);
    } else {
      list = group === "class" ? Object.entries(data.detector.by_class).map(([key, row]) => [classNames[key] || key,row]) :
        data.clips.map(row => [row.video.toUpperCase(),row.metrics]);
    }
    const headings = [group === "class" ? "Lớp" : "Video",...fields.map(([,label]) => label)];
    table("evaluationTable",headings,list.map(([label,row]) => [label,...fields.map(([key]) => fieldValue(key,row[key]))]));
    evaluationCsv = [headings,...list.map(([label,row]) => [label,...fields.map(([key]) => row[key] ?? "")])];
    el("downloadEvaluation").disabled = !list.length;
    el("evaluationNote").textContent = tracking ?
      "Tracking dùng box cố định và pseudo-ID Reviewed25. FPS đo riêng bước gán ID từ cache. FPS toàn pipeline, khi có, bao gồm xác minh dữ liệu và chấm detector." :
      "Precision, recall và F1 tính tại IoU ghép 0,50. AP tính trên box đầu ra sau lọc, mỗi video lấy trung bình các lớp có nhãn. FPS bước V2 bao gồm đọc ảnh, suy luận và chấm detection. FPS toàn pipeline, khi có, đo riêng và bao gồm hậu xử lý xe tải và tracking.";
  }
  function comparison(reset = false) {
    const tracking = el("comparisonTask").value === "track";
    const fields = tracking ? trackingFields : [...detectionFields,["map50","mAP50"],["map50_95","mAP50–95"]];
    const selector = el("comparisonMetric");
    if (reset || !selector.options.length) {
      selector.replaceChildren(...fields.map(([key,label]) => new Option(label,key)));
      selector.value = tracking ? "IDF1" : "f1";
    }
    const metric = selector.value;
    const rows = (tracking ? Object.entries(data.tracker_methods).map(([key,row]) => [names[key] || key,row]) :
      data.detector_runs.map(row => [row.label,row])).sort((a,b) => {
        if (!valid(a[1][metric])) return valid(b[1][metric]) ? 1 : 0;
        if (!valid(b[1][metric])) return -1;
        return metric === "IDSW" ? a[1][metric]-b[1][metric] : b[1][metric]-a[1][metric];
      });
    const maximum = Math.max(1,...rows.filter(([,row]) => valid(row[metric])).map(([,row]) => row[metric]));
    el("comparisonChart").replaceChildren(...rows.map(([name,row]) => {
      const line = document.createElement("div"), label = document.createElement("span"), value = document.createElement("span");
      const track = document.createElement("div"), fill = document.createElement("div");
      line.className = "rank-row"; track.className = "rank-track"; fill.className = "rank-fill";
      fill.style.width = valid(row[metric]) ? Math.max(0,row[metric]/maximum*100)+"%" : "0";
      label.textContent = name; value.textContent = fieldValue(metric,row[metric]);
      track.append(fill); line.append(label,track,value);
      return line;
    }));
    table("comparisonTable",["Cấu hình",...fields.map(([,label]) => label)],rows.map(([name,row]) =>
      [name,...fields.map(([key]) => fieldValue(key,row[key]))]));
    el("comparisonNote").textContent = tracking ?
      "Cùng box detector và quy tắc chấm ID. Ô trống là chỉ số chưa được xuất trong báo cáo của cấu hình đó." :
      "Cùng nhãn tham chiếu và IoU ghép 0,50. Mỗi cấu hình dùng ngưỡng đã báo cáo. Bản hậu xử lý chỉ có điểm tại ngưỡng đã chốt.";
  }

  const defaults = {device:"cpu",speed:"1",interval:"10",confidence:"0",showBoxes:true,showIds:true,showTrails:false,mergeRiders:true};
  let preferences = {...defaults};
  try { Object.assign(preferences, JSON.parse(localStorage.getItem("campusflow-settings")) || {}); } catch {}
  const settings = el("settingsForm");
  function apply(values) {
    for (const [key,value] of Object.entries(defaults)) {
      const field = settings.elements.namedItem(key), target = key === "device" ? el("upload").elements.namedItem("device") : el(key);
      const prop = typeof value === "boolean" ? "checked" : "value";
      field[prop] = values[key];
      if (target[prop] !== field[prop]) {
        target[prop] = field[prop];
        if (key === "mergeRiders" && !job) continue;
        target.dispatchEvent(new Event(key === "confidence" ? "input" : "change"));
      }
    }
  }
  function saveSettings(values) {
    preferences = values;
    try {
      localStorage.setItem("campusflow-settings",JSON.stringify(values));
      el("settingsStatus").textContent = "Đã lưu";
    } catch { el("settingsStatus").textContent = "Đã áp dụng cho phiên này"; }
    apply(values);
  }
  apply(preferences);
  settings.onsubmit = event => {
    event.preventDefault();
    saveSettings(Object.fromEntries(Object.entries(defaults).map(([key,value]) =>
      [key,settings.elements.namedItem(key)[typeof value === "boolean" ? "checked" : "value"]])));
  };
  el("resetSettings").onclick = () => saveSettings({...defaults});
  for (const id of ["evaluationTask","evaluationGroup","evaluationTracker"]) el(id).onchange = () => { if (data) evaluation(); };
  el("comparisonTask").onchange = () => { if (data) comparison(true); };
  el("comparisonMetric").onchange = () => { if (data) comparison(); };
  el("downloadEvaluation").onclick = () => {
    if (!evaluationCsv) return;
    const csv = evaluationCsv.map(row => row.map(x => '"' + String(x).replaceAll('"','""') + '"').join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob(["\uFEFF",csv],{type:"text/csv;charset=utf-8"}));
    const link = document.createElement("a"); link.href = url; link.download = "campusflow-evaluation.csv"; link.click();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  };
  for (const button of document.querySelectorAll("[data-open-sample]")) button.onclick = () => {
    location.hash = "tracking";
    el("sample").value = button.dataset.openSample;
    el("openSample").click();
  };
  window.addEventListener("hashchange",navigate);
  gateReportsReady.then(result => { defaultFlows = result; schoolFlow(); });
  document.addEventListener("flowchange", () => { if (location.hash === "#operations") operations(); });
  document.addEventListener("flowpoint", () => {
    if (location.hash === "#operations" && drawing) el("operationsPreviewLabel").textContent = "Chọn điểm thứ hai trên video.";
  });
  el("operationsDraw").onclick = () => {
    el("tracked").click();
    el("draw").click();
    el("operationsPreviewLabel").textContent = drawing ? "Bấm hai điểm trên video để đặt vạch." : "";
  };
  el("schoolLighting").onchange = schoolStats;
  el("schoolFlowClass").onchange = schoolFlow;
  el("schoolFlowSource").onchange = schoolFlow;
  el("saveSchoolFlow").onclick = () => {
    if (!job?.sample || !line || el("export").disabled) return;
    const counts = Object.fromEntries(classes.map(([key]) => [key,0]));
    for (const event of events) counts[event.category]++;
    savedFlows[job.sample] = {seconds:job.frames/job.fps,line:[...line],keyframes:gateKeyframes,riders:riderMode,counts};
    try {
      localStorage.setItem(flowStorage,JSON.stringify(savedFlows));
      el("saveSchoolFlowStatus").textContent = "Đã lưu. Mở So sánh các trường để xem.";
    } catch { el("saveSchoolFlowStatus").textContent = "Đã thêm vào bảng trong phiên này."; }
  };
  for (const button of document.querySelectorAll("[data-flow-filter]")) button.onclick = () => {
    flowFilter = button.dataset.flowFilter;
    for (const option of document.querySelectorAll("[data-flow-filter]")) {
      option.setAttribute("aria-pressed",option === button);
    }
    operations();
  };
  async function openOperationsSample(useSaved = false) {
    const form = new FormData();
    const sample = el("operationsSampleSelect").value;
    form.set("sample",sample);
    preferSavedGateLine = useSaved;
    const pendingSample = start(form);
    el("operationsPreviewLabel").textContent = "";
    el("operationsMessage").textContent = "Đang mở " + sample.toUpperCase() + "…";
    await pendingSample;
    if (location.hash === "#operations") operations();
  }
  el("operationsSample").onclick = () => openOperationsSample();
  Promise.all([fetch("/api/samples").then(response => {
    if (!response.ok) throw new Error("Không đọc được danh sách clip mẫu.");
    return response.json();
  }),gateReportsReady]).then(([samples,reports]) => {
    for (const id of ["sample","operationsSampleSelect","trafficSampleSelect"]) {
      const selector = el(id), previous = selector.value || "hust_002";
      selector.replaceChildren(...Object.keys(schools).flatMap(site => {
        const options = samples.filter(sample => sample.id.startsWith(site+"_"));
        if (!options.length) return [];
        const group = document.createElement("optgroup");
        group.label = schools[site];
        group.append(...options.map(sample => new Option(sample.id.toUpperCase() +
          (sample.lighting === "day" ? " · Ngày" : " · Đêm") + (sample.line || reports[sample.id] ? " · Có vạch" : ""),sample.id)));
        return [group];
      }));
      if (samples.some(sample => sample.id === previous)) selector.value = previous;
    }
    el("operationsSample").disabled = !samples.length;
    el("trafficSample").disabled = !samples.length;
  }).catch(error => { el("operationsMessage").textContent = error.message; });
  navigate();
}
