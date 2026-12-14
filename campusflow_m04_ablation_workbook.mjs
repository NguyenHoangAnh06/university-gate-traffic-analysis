import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const out = path.resolve("project/outputs/campusflow_v268_m04_ablation");
const temp = path.dirname(fileURLToPath(import.meta.url));
const analysis = JSON.parse(await fs.readFile(path.join(out,"analysis.json"),"utf8"));
const wb = Workbook.create();
const cover = wb.worksheets.add("Tổng hợp");
const h1 = wb.worksheets.add("H1 Confidence");
const h2 = analysis.H2 ? wb.worksheets.add("H2 NMS") : null;
const h3 = wb.worksheets.add("H3 Evaluation IoU");
const fp = wb.worksheets.add("Loại lỗi FP");
const validationFiles = ["external_visdrone_val.csv","external_visdrone_test-dev.csv"];
const externalRows = [];
for (const filename of validationFiles) {
  try {
    const content = await fs.readFile(path.join(out,filename),"utf8");
    for (const line of content.trim().split(/\r?\n/).slice(1)) externalRows.push(line.split(","));
  } catch (error) { if (error.code !== "ENOENT") throw error; }
}
const external = externalRows.length ? wb.worksheets.add("Kiểm chứng VisDrone") : null;
const base = analysis.baseline;

function style(sheet, widths, title, notes) {
  sheet.showGridLines = false;
  sheet.tabColor = "#173756";
  for (const [i,width] of widths.entries()) sheet.getCell(0,i).format.columnWidthPx = width;
  sheet.getRange("A1").values = [[title]];
  sheet.getRange("A1").format.font = {name:"Arial",size:15,bold:true,color:"#173756"};
  sheet.getRangeByIndexes(0,0,1,widths.length).format.rowHeight = 26;
  for (const [i,note] of notes.entries()) {
    const cell = sheet.getCell(i+1,0);
    cell.values = [[note]];
    cell.format.font = {name:"Arial",size:10,color:"#42566D",italic:true};
  }
}

function grid(sheet, row, headings, data, columns, name, numberFormats) {
  const cols = headings.length;
  sheet.getRangeByIndexes(row-1,0,1,cols).values = [headings];
  const body = sheet.getRangeByIndexes(row,0,data.length,cols);
  body.values = data.map(item => columns.map(key => item[key] ?? null));
  body.format.font = {name:"Arial",size:10,color:"#182B42"};
  body.format.rowHeight = 17;
  for (const [index,fmt] of Object.entries(numberFormats))
    sheet.getRangeByIndexes(row,Number(index),data.length,1).setNumberFormat(fmt);
  const table = sheet.tables.add(sheet.getRangeByIndexes(row-1,0,data.length+1,cols),true,name);
  table.style = "TableStyleMedium2";
  table.showFilterButton = true;
  table.getHeaderRowRange().format = {fill:"#173756",font:{name:"Arial",size:10,color:"#FFFFFF",bold:true},
    horizontalAlignment:"center",verticalAlignment:"center",rowHeight:23};
}

const labels = {
  micro_f1:"Micro F1 cao nhất",macro_f1:"Macro F1 cao nhất",
  fp_reduction_at_most_2pp_recall_loss:"Giảm FP, mất ≤ 2 đpt recall"
};
const selection = Object.entries(analysis.selected).map(([key,value])=>({name:labels[key],...value}));
const coverData = [{name:"Baseline",...base,fp_reduction:0,tp_retention:1,f1_delta:0,recall_delta:0},...selection];

style(cover,[226,70,89,82,108,108,108,100,100,100,96,106,105,97],"CampusFlow V268 | M04 FCOS ResNet50-FPN",[
  "11 video · 21.927 khung hình · Nhãn tham chiếu bản nháp · So sánh detector tại Evaluation IoU 0,50.",
  "mAP baseline được tái tạo bằng AP 101 điểm tại 10 ngưỡng IoU. H3 chỉ đo độ nhạy của phép chấm.",
  analysis.H2 ? "Các lựa chọn trong bảng được xếp theo kết quả chẩn đoán trên CampusFlow V268." :
    "Kết quả tạm thời từ H1 và H3. H2 đang chạy, lựa chọn hiện tại chỉ dựa trên H1."
]);
grid(cover,6,["Tiêu chí","Nhánh","Confidence","NMS IoU","TP","FP","FN","Precision","Recall","Micro F1","Macro F1","Giảm FP","Giữ TP","Δ Micro F1"],
 coverData,["name","experiment","confidence","nms_iou","TP","FP","FN","precision","recall","f1","macro_f1","fp_reduction","tp_retention","f1_delta"],
 "BestConfigurations",{2:"0.00",3:"0.00",4:"#,##0",5:"#,##0",6:"#,##0",7:"0.00%",8:"0.00%",9:"0.00%",10:"0.00%",11:"0.00%",12:"0.00%",13:"+0.00%;-0.00%;0.00%"});
cover.getRange("A13:B14").values = [["mAP@0,50:0,95",base.mAP50_95],["AP@0,50",base.mAP50]];
cover.getRange("B13:B14").setNumberFormat("0.00%");

const basicHead = ["Ngưỡng","TP","FP","FN","Precision","Recall","Micro F1","Macro F1"];
const basicKeys = ["threshold","TP","FP","FN","precision","recall","f1","macro_f1"];
const basicFmt = {0:"0.00",1:"#,##0",2:"#,##0",3:"#,##0",4:"0.00%",5:"0.00%",6:"0.00%",7:"0.00%"};
const basicWidths = [100,115,115,115,103,103,103,103];
const sweeps = [
  [h1,"H1 | Ngưỡng điểm dự đoán","NMS 0,50 và Evaluation IoU 0,50. Dùng lại dự đoán đã lưu.",analysis.H1,"ConfidenceResults"],
  [h3,"H3 | Ngưỡng IoU đánh giá","Confidence 0,25 và NMS 0,50. Phép chấm thay đổi trên cùng dự đoán.",analysis.H3,"EvaluationIoUResults"],
];
for (const [sheet,title,note,data,name] of sweeps) {
  style(sheet,basicWidths,title,[note]);
  grid(sheet,4,basicHead,data,basicKeys,name,basicFmt);
}
if (h2) {
  style(h2,[...basicWidths,120,140,100,96,92,200],"H2 | Ngưỡng NMS",[
    "Confidence 0,25 và Evaluation IoU 0,50. Dùng lại ứng viên trước NMS từ cùng lượt chạy checkpoint.",
    "Thời gian GPU ước tính theo ngưỡng gồm phần xử lý dùng chung và NMS của ngưỡng đó."
  ]);
  grid(h2,5,[...basicHead,"Box trước NMS","Box sau NMS","FP trùng","mAP50:95","AP50","GPU hậu xử lý, ms/khung"],analysis.H2,
    [...basicKeys,"boxes_before_nms","boxes_after_nms_before_cap","duplicate_FP","mAP50_95","mAP50",
      "estimated_postprocessing_gpu_ms_per_frame"],"NMSResults",
    {...basicFmt,8:"#,##0",9:"#,##0",10:"#,##0",11:"0.00%",12:"0.00%",13:"0.00"});
}
style(fp,[330,145,145],"Baseline | Phân loại FP",[
  "Các loại lỗi dựa trên mức chồng lấp với nhãn tham chiếu V268. Ứng viên nền có thể chứa đối tượng thiếu nhãn."
]);
const groups = Object.entries(analysis.fp_groups).map(([name,count])=>({name,count,share:count/base.FP}));
grid(fp,4,["Loại FP","Số hộp","Tỷ lệ trên FP"],groups,["name","count","share"],"ErrorGroups",{1:"#,##0",2:"0.00%"});
if (external) {
  style(external,[112,85,98,101,360,100,100,100,99,84,91,96,96,91],"Kiểm chứng ngoài CampusFlow | VisDrone2019-DET",[
    "Các cấu hình đã chọn trên CampusFlow được giữ cố định khi chấm hai split VisDrone."
  ]);
  const data=externalRows.map((r)=>({split:r[1],images:+r[2],confidence:+r[3],nms:+r[4],configuration:r[6],
    TP:+r[7],FP:+r[8],FN:+r[9],precision:+r[10],recall:+r[11],f1:+r[12],macro:+r[13],map:+r[14]}));
  grid(external,4,["Split","Số ảnh","Confidence","NMS IoU","Cấu hình","TP","FP","FN","Precision","Recall","Micro F1","Macro F1","mAP50:95"],
    data,["split","images","confidence","nms","configuration","TP","FP","FN","precision","recall","f1","macro","map"],"ExternalEvaluation",
    {1:"#,##0",2:"0.00",3:"0.00",5:"#,##0",6:"#,##0",7:"#,##0",8:"0.00%",9:"0.00%",10:"0.00%",11:"0.00%",12:"0.00%"});
}

wb.recalculate();
for (const [index,sheet] of [cover,h1,h2,h3,fp,external].filter(Boolean).entries()) {
  const area = sheet===cover ? "A1:N14" : sheet===fp ? "A1:F10" : sheet===h2 ? "A1:N13" : external===sheet ? "A1:M12" : "A1:H13";
  const preview=await wb.render({sheetName:sheet.name,range:area,scale:1,format:"png"});
  await fs.writeFile(path.join(temp,`ablation_sheet_${index}.png`),new Uint8Array(await preview.arrayBuffer()));
}
const check = await wb.inspect({kind:"table",range:"'Tổng hợp'!A6:N10",tableMaxRows:5,tableMaxCols:14,maxChars:4200});
console.log(check.ndjson);
const file = path.join(out,"experiment_summary.xlsx");
await (await SpreadsheetFile.exportXlsx(wb)).save(file);
