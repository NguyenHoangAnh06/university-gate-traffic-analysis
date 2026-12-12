"use strict";
{
  const names = {
    botsort:"BoT-SORT · buffer 30", botsort60:"BoT-SORT · buffer 60", iou:"IoU + Hungarian + vận tốc",
    bytetrack:"ByteTrack", bytetrack_motion:"ByteTrack + nối offline", ocsort:"OC-SORT", tracktrack:"TrackTrack"
  };
  const classNames = Object.fromEntries(classes.map(([key,label]) => [key,label]));
  const pages = ["overview","tracking","evaluation","comparison","settings"];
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
    if (page !== "tracking") video.pause();
    if (page === "tracking") requestAnimationFrame(paint);
    if (page === "overview") {
      fetch("/api/session").then(res => res.ok ? res.json() : []).then(renderJobs).catch(() => renderJobs([]));
    }
    if (["overview","evaluation","comparison"].includes(page)) benchmark().then(() => {
      if (page === "overview") overview();
      if (page === "evaluation") evaluation();
      if (page === "comparison") comparison();
    }).catch(error => { el("status").textContent = error.message; });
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
  navigate();
}
