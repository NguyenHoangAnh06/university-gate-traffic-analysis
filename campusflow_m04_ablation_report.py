"""Assemble the CampusFlow M04 ablation tables and figures from measured caches."""
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from campusflow_m04_ablation import (
    ARCHIVE, BASE_NMS, BASE_SCORE, CLASSES, CONFIDENCE, EVAL_IOU, NMS, OUT,
    manifest_and_rois, read_json, save_json, write_csv,
)
from campusflow_m04_ablation_score import ERRORS, H1_BASE, load_field

CACHE = OUT / "scoring_cache"
PLOTS = OUT / "plots"
COLORS = ("#16877C","#CC5652","#C89137","#3477A9","#766AA7","#586275")


def metrics(counts):
    tp, fp, fn = map(int, np.asarray(counts).sum(axis=0) if np.ndim(counts) == 2 else counts)
    return dict(TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp) if tp+fp else 0.0,
                recall=tp/(tp+fn) if tp+fn else 0.0, f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.0)


def experiment_rows(videos, family, thresholds, source, ap=None):
    totals, per_class, per_video = [], [], []
    counts = {}
    for idx, value in enumerate(thresholds):
        counts[value] = per_clip = {video: source(video,idx,value) for video in videos}
        all_classes = np.sum(list(per_clip.values()), axis=0)
        identity = dict(experiment=family,threshold=value,
                        confidence=value if family=="H1" else BASE_SCORE,
                        nms_iou=value if family=="H2" else BASE_NMS,
                        evaluation_iou=value if family=="H3" else 0.50)
        event = dict(identity, **metrics(all_classes), macro_f1=float(np.mean([metrics(c)["f1"] for c in all_classes])))
        event["is_original"] = value == {"H1":BASE_SCORE,"H2":BASE_NMS,"H3":0.50}[family]
        if ap is not None:
            event.update(mAP50_95=ap[f"{value:.2f}"]["mAP50_95"], mAP50=ap[f"{value:.2f}"]["mAP50"])
        if family == "H2":
            paths = [CACHE / f"nms_{value:.2f}_{video}.npz" for video in videos]
            counts_summed = np.sum([load_field(path,"size_sum") for path in paths],axis=0)
            sums = {key:sum(float(load_field(path,key)) for path in paths)
                    for key in ("nms_ms","shared_ms","sweep_total_wall_ms","frames","after_image_cap","in_roi_count")}
            event.update(boxes_before_nms=int(counts_summed[0]),boxes_after_nms_before_cap=int(counts_summed[1]),
                         boxes_after_image_cap=int(sums["after_image_cap"]), boxes_after_roi_before_confidence=int(sums["in_roi_count"]),
                         duplicate_FP=sum(int(load_field(path,"duplicates").sum()) for path in paths),
                         nms_gpu_ms_total=sums["nms_ms"], shared_postprocessing_gpu_ms_total=sums["shared_ms"],
                         estimated_postprocessing_gpu_ms_per_frame=(sums["nms_ms"]+sums["shared_ms"])/sums["frames"],
                         all_thresholds_postprocessing_wall_ms_total=sums["sweep_total_wall_ms"])
        totals.append(event)
        for cls_idx, name in enumerate(CLASSES):
            per_class.append(dict(identity, scope="dataset", video="", class_name=name, **metrics(all_classes[cls_idx])))
            for video, video_counts in per_clip.items():
                per_class.append(dict(identity, scope="video", video=video, class_name=name, **metrics(video_counts[cls_idx])))
        per_video.extend(dict(identity,video=video,**metrics(video_counts),
                              macro_f1=float(np.mean([metrics(c)["f1"] for c in video_counts])))
                         for video,video_counts in per_clip.items())
    return totals,per_class,per_video,counts


def format_plots():
    PLOTS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.dpi":150,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","font.size":10,
                         "axes.labelcolor":"#26354c","text.color":"#16243a","axes.edgecolor":"#9baec1"})


def chart(rows, fields, title, xlabel, ylabel, filename, baseline):
    fig, ax = plt.subplots(figsize=(8.4,4.6),layout="constrained")
    xs = [r["threshold"] for r in rows]
    for index, (key,label) in enumerate(fields):
        y = [r[key] for r in rows]
        ax.plot(xs,y,"o-",label=label,color=COLORS[index],lw=2.1,ms=5)
    ax.axvline(baseline,color="#64748b",ls="--",lw=1,label="Baseline")
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel,xticks=xs)
    ax.grid(axis="y",alpha=.22)
    ax.legend(frameon=False,ncols=2)
    if fields[0][0] == "TP":
        ax.ticklabel_format(style="plain",axis="y")
        ax.yaxis.set_major_formatter(lambda value,pos: f"{value:,.0f}")
    fig.savefig(PLOTS/filename)
    plt.close(fig)


def plots(h1, h3, breakdown, paths, h2=None):
    format_plots()
    series = (("precision","Precision"),("recall","Recall"),("f1","Micro F1"),("macro_f1","Macro F1"))
    counts = (("TP","TP"),("FP","FP"),("FN","FN"))
    chart(h1,series,"Operating metrics by confidence","Confidence","Score","confidence_vs_precision_recall_f1.png",BASE_SCORE)
    chart(h1,counts,"Detections by confidence","Confidence","Boxes","confidence_vs_tp_fp_fn.png",BASE_SCORE)
    chart(h3,counts,"Sensitivity to evaluation IoU","Evaluation IoU","Boxes","evaluation_iou_vs_tp_fp_fn.png",0.5)
    if h2:
        chart(h2,series,"Operating metrics by NMS IoU","NMS IoU","Score","nms_vs_precision_recall_f1.png",BASE_NMS)
        chart(h2,counts,"Detections by NMS IoU","NMS IoU","Boxes","nms_vs_tp_fp_fn.png",BASE_NMS)
    edges=np.linspace(0,1,101)
    all_scores=np.zeros((2,100),dtype=np.int64)
    for path in paths:
        with np.load(path) as data:
            scores=data["scores"]
            matched=data["matched"][0]
            for i,kind in enumerate((matched,~matched)):
                all_scores[i]+=np.histogram(scores[kind].astype(np.float64),bins=edges)[0]
    operating=np.sum([load_field(p,"confidence_hists") for p in paths],axis=0)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for ax,hist,title,start in zip(axes,[all_scores,operating],["All retained scores","Operating point and above"],[0,.25],strict=True):
        for index,(bins,label) in enumerate(zip(hist,("TP","FP"),strict=True)):
            ax.stairs(bins,edges,label=label,color=COLORS[index],lw=2)
        ax.axvline(BASE_SCORE,color="#64748b",ls="--",lw=1,label="Baseline threshold")
        ax.set(title=title,xlabel="Confidence",ylabel="Boxes",xlim=(start,1),yscale="symlog",ylim=(0,None))
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Confidence distribution for TP and FP at evaluation IoU 0.50")
    fig.savefig(PLOTS/"confidence_tp_fp_distribution.png")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.4,4.6),layout="constrained")
    hist=np.sum([load_field(p,"iou_hists") for p in paths],axis=0)
    edges=np.linspace(0,1,hist.shape[1]+1)
    for index,(bins,label) in enumerate(zip(hist,("Best same-class IoU","Best IoU across scored classes"),strict=True)):
        ax.stairs(bins,edges,label=label,color=COLORS[index],lw=2)
    ax.set(title="Best reference overlap for baseline FP",xlabel="Maximum IoU",ylabel="Boxes",
           xlim=(0,1),yscale="symlog",ylim=(0,None))
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(PLOTS/"fp_max_iou_distribution.png")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
    for row in reversed(h1):
        ax.scatter(row["recall"],row["precision"],color=COLORS[0],s=29)
        ax.annotate(f'{row["threshold"]:.2f}',(row["recall"],row["precision"]),xytext=(5,4),textcoords="offset points",fontsize=8)
    ax.plot([row["recall"] for row in h1],[row["precision"] for row in h1],color=COLORS[0],lw=1.6)
    ax.set(title="Precision–recall at the tested confidence thresholds",xlabel="Recall",ylabel="Precision")
    ax.grid(alpha=.2)
    fig.savefig(PLOTS/"precision_recall_curve.png")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    bottom=np.zeros(len(CLASSES),dtype=np.int64)
    for index,name in enumerate(ERRORS):
        values=breakdown[:,index]
        ax.bar(CLASSES,values,bottom=bottom,label=name,color=COLORS[index])
        bottom+=values
    ax.set(title="Baseline FP categories by predicted class",ylabel="Boxes")
    ax.yaxis.set_major_formatter(lambda value,pos: f"{value:,.0f}")
    ax.legend(frameon=False,ncols=2,fontsize=8)
    fig.savefig(PLOTS/"fp_error_breakdown.png")
    plt.close(fig)


def selections(detector_rows, baseline):
    keys = (("micro_f1",lambda r:(r["f1"],r["recall"],-r["FP"])),
            ("macro_f1",lambda r:(r["macro_f1"],r["f1"],r["recall"])),
            ("fp_reduction_at_most_2pp_recall_loss",lambda r:(-r["FP"],r["f1"],r["recall"])))
    result = {}
    for name, sort_key in keys:
        choices = [r for r in detector_rows if name != "fp_reduction_at_most_2pp_recall_loss" or
                   r["recall"] >= baseline["recall"]-.02-1e-12]
        best=max(choices,key=sort_key)
        result[name]=dict(best,fp_reduction=1-best["FP"]/baseline["FP"],tp_retention=best["TP"]/baseline["TP"],
                          f1_delta=best["f1"]-baseline["f1"],macro_f1_delta=best["macro_f1"]-baseline["macro_f1"],
                          recall_delta=best["recall"]-baseline["recall"])
    return result


def fp_breakdown(videos, matrices):
    rows=[]
    for video,matrix in [("all",np.sum(matrices,axis=0)),*zip(videos,matrices,strict=True)]:
        for cls,counts in [("all",matrix.sum(axis=0)),*zip(CLASSES,matrix,strict=True)]:
            for error,count in zip(ERRORS,counts,strict=True):
                rows.append(dict(video=video,class_name=cls,error_type=error,FP=int(count),
                                 share_of_group_FP=count/counts.sum() if counts.sum() else 0.0))
    return rows


def aggregate():
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest,_=manifest_and_rois(archive)
    videos=sorted(manifest["videos_included"])
    paths={v:CACHE/f"saved_{v}.npz" for v in videos}
    full=read_json(OUT/"saved_baseline_result.json")
    h1,h1_class,h1_video,h1_counts=experiment_rows(videos,"H1",CONFIDENCE,
        lambda v,i,t: load_field(paths[v],"h1")[i])
    h3,h3_class,h3_video,h3_counts=experiment_rows(videos,"H3",EVAL_IOU,
        lambda v,i,t: load_field(paths[v],"h3")[i])
    write_csv(OUT/"h1_confidence_sweep.csv",h1)
    write_csv(OUT/"h3_evaluation_iou_sweep.csv",h3)
    errors=[load_field(paths[v],"errors") for v in videos]
    write_csv(OUT/"fp_error_breakdown.csv",fp_breakdown(videos,errors))
    base=h1[H1_BASE]
    base.update(mAP50_95=full["AP"]["mAP50_95"],mAP50=full["AP"]["mAP50"])
    class_rows=h1_class+h3_class
    video_rows=h1_video+h3_video
    h2=None
    if (OUT/"nms_ap_result.json").exists():
        nms_ap=read_json(OUT/"nms_ap_result.json")
        h2,h2_class,h2_video,h2_counts=experiment_rows(videos,"H2",NMS,
            lambda v,i,t:load_field(CACHE/f"nms_{t:.2f}_{v}.npz","counts"),nms_ap["AP"])
        if any(h2[NMS.index(BASE_NMS)][metric]!=base[metric] for metric in ("TP","FP","FN","precision","recall","f1")):
            raise ValueError("NMS operating baseline differs from archived predictions")
        write_csv(OUT/"h2_nms_sweep.csv",h2)
        class_rows+=h2_class
        video_rows+=h2_video
    write_csv(OUT/"per_class_metrics.csv",class_rows)
    write_csv(OUT/"per_video_metrics.csv",video_rows)
    plots(h1,h3,np.sum(errors,axis=0),list(paths.values()),h2)
    # Keep the verified operating point and AP independent of the selection logic.
    verification=read_json(OUT/"baseline_verification.json")
    verification["saved_predictions_reproduction"]=full
    if (OUT/"inference_pilot.json").exists():
        verification["inference_pilot"]=read_json(OUT/"inference_pilot.json")
    if h2:
        verification["full_rerun_nms_0_50"]=dict(
            nms_ap["AP"][f"{BASE_NMS:.2f}"], map_delta=nms_ap["baseline_mAP50_95_delta"],
            operating_counts_exact_per_video_and_class=True)
    save_json(OUT/"baseline_verification.json",verification)
    choose=selections(h1+(h2 or []),base)
    effect_config=choose["fp_reduction_at_most_2pp_recall_loss"]
    all_configs={("H1",key):value for key,value in h1_counts.items()}
    if h2:
        all_configs.update({("H2",key):value for key,value in h2_counts.items()})
    config=all_configs[(effect_config["experiment"],effect_config["threshold"])]
    base_clips=h1_counts[BASE_SCORE]
    by_video=sorted([(v,int(base_clips[v][:,1].sum()-config[v][:,1].sum())) for v in videos],key=lambda item:-item[1])
    class_drop=np.sum([base_clips[v][:,1]-config[v][:,1] for v in videos],axis=0)
    by_class=sorted(zip(CLASSES,map(int,class_drop),strict=True),key=lambda item:-item[1])
    fp_per_class=np.sum(errors,axis=0).sum(axis=1)
    fp_per_video={v:int(err.sum()) for v,err in zip(videos,errors,strict=True)}
    branch_effects={}
    for group, branch in [("H1",h1)] + ([("H2",h2)] if h2 else []):
        alternative=max([row for row in branch if not row["is_original"]],key=lambda row:row["f1"])
        threshold=alternative["threshold"]
        candidate=all_configs[(group,threshold)]
        class_drop=np.sum([base_clips[v][:,1]-candidate[v][:,1] for v in videos],axis=0)
        clip_drop={v:int(base_clips[v][:,1].sum()-candidate[v][:,1].sum()) for v in videos}
        cls=int(class_drop.argmax())
        clip=max(clip_drop,key=clip_drop.get)
        branch_effects[group]=dict(threshold=threshold, class_name=CLASSES[cls], drop_class=int(class_drop[cls]),
                                   video=clip,drop_video=clip_drop[clip])
    localization=ERRORS.index("localization")
    locals_per_class=np.sum(errors,axis=0)[:,localization]
    loc_cls=int(locals_per_class.argmax())
    locals_per_clip={v:int(e[:,localization].sum()) for v,e in zip(videos,errors,strict=True)}
    loc_video=max(locals_per_clip,key=locals_per_clip.get)
    branch_effects["H3"]=dict(class_name=CLASSES[loc_cls],localization_class=int(locals_per_class[loc_cls]),
                              video=loc_video,localization_video=locals_per_clip[loc_video])
    analysis={
        "frames":manifest["frames_total"],"videos":videos,"baseline":base,"branch_effects":branch_effects,"H1":h1,"H2":h2,"H3":h3,"selected":choose,
        "H1_selected":selections(h1,base), "H2_selected":selections(h2,base) if h2 else None,
        "fp_groups":dict(zip(ERRORS,map(int,np.sum(errors,axis=0).sum(axis=0)),strict=True)),
        "largest_baseline_fp_class":CLASSES[int(fp_per_class.argmax())],
        "largest_baseline_fp_video":max(fp_per_video,key=fp_per_video.get),
        "fp_change_under_recall_constraint_by_class":by_class,"fp_change_under_recall_constraint_by_video":by_video,
    }
    save_json(OUT/"analysis.json",analysis)
    return analysis


if __name__=="__main__":
    aggregate()
