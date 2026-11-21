#!/usr/bin/env python3
"""Report-ready B0 diagnostics from validated NPZs; no motion regeneration."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.evaluation import derivative

HUMAN, ROBOT, SCALED = "#2166ac", "#b2182b", "#1b7837"
SIX = ("P4_37", "P8_67", "P6_47", "P3_28", "P9_75", "P6_46")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(stem.with_suffix("." + extension), dpi=210, bbox_inches="tight")
    plt.close(fig)


def xyz_traj(ax, human, robot, scale, mode):
    if mode == "world":
        h, r = human, robot
        label_h, title = "SMPL root", "Original world XY"
    elif mode == "origin":
        h, r = human-human[0], robot-robot[0]
        label_h, title = "SMPL root", "Origin-aligned XY"
    else:
        h, r = scale*(human-human[0]), robot-robot[0]
        label_h, title = f"SMPL root × {scale:.1f}", "Origin-aligned, scale-corrected XY"
    for data,color,label in ((h,HUMAN,label_h),(r,ROBOT,"G1 root")):
        ax.plot(data[:,0],data[:,1],color=color,label=label,linewidth=1.6)
        ax.scatter(data[0,0],data[0,1],color=color,marker="o",s=35,zorder=4)
        ax.scatter(data[-1,0],data[-1,1],color=color,marker="X",s=48,zorder=4)
    ax.set(xlabel="X (m)",ylabel="Y (m)",title=title)
    ax.set_aspect("equal",adjustable="datalim")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8,loc="best")


def plot_clip(sid, base, out, root_row, robot_row):
    with np.load(PROJECT/"outputs/gt_human"/f"{sid}.npz",allow_pickle=False) as h, \
         np.load(PROJECT/"outputs/gt_g1"/f"{sid}.npz",allow_pickle=False) as r, \
         np.load(base/"diagnostics/com"/f"{sid}.npz",allow_pickle=False) as com, \
         np.load(base/"diagnostics/contact"/f"{sid}.npz",allow_pickle=False) as contact, \
         np.load(base/"diagnostics/joint_dynamics"/f"{sid}.npz",allow_pickle=False) as dyn:
        indices, fps = h["frame_indices"], float(h["fps"])
        if not (np.array_equal(indices,r["frame_indices"]) and
            np.array_equal(indices,com["frame_indices"]) and
            np.array_equal(h["stance"],r["stance"]) and
            np.array_equal(h["stance"],contact["stance"])):
            raise ValueError(f"{sid}: mismatched frame/contact arrays")
        t=indices/fps
        valid=h["validity"].astype(bool)&r["success"].astype(bool)
        human, robot=h["root_pos_m"],r["root_pos_m"]
        scale=float(root_row["gmr_effective_pelvis_scale"])
        fig,axes=plt.subplots(1,3,figsize=(17,5),layout="constrained")
        for ax,mode in zip(axes,("world","origin","scale")):
            xyz_traj(ax,human,robot,scale,mode)
        axes[1].text(.02,.02,f"3D RMSE: {float(root_row['root_rmse_raw_m']):.3f} m\n"
            f"3D endpoint: {float(root_row['endpoint_error_raw_m']):.3f} m\n"
            f"XY endpoint: {float(root_row['endpoint_horizontal_error_raw_m']):.3f} m",
            transform=axes[1].transAxes,va="bottom",bbox=dict(facecolor="white",alpha=.8),fontsize=8)
        endpoint_scaled=np.linalg.norm((robot[-1]-robot[0])-scale*(human[-1]-human[0]))
        axes[2].text(.02,.02,f"3D RMSE: {float(root_row['root_rmse_scale_corrected_m']):.3f} m\n"
            f"3D endpoint: {endpoint_scaled:.3f} m",transform=axes[2].transAxes,
            va="bottom",bbox=dict(facecolor="white",alpha=.8),fontsize=8)
        fig.suptitle(f"{sid} | circles: start, crosses: end | XY plot; 3D error annotations")
        save(fig,out/"figures/per_clip"/f"{sid}_A_root_trajectory")

        ref=scale*(human-human[0]); tracked=robot-robot[0]
        err=np.linalg.norm(tracked-ref,axis=1)
        rv=derivative(robot,fps,indices,valid)
        hv=derivative(human,fps,indices,valid)
        vel_err=np.linalg.norm(rv-scale*hv,axis=1)
        fig,axes=plt.subplots(5,1,figsize=(11,10),sharex=True,layout="constrained")
        for j,label in enumerate(("X","Y","relative Z")):
            axes[j].plot(t,ref[:,j],color=SCALED,label="SMPL × 0.9")
            axes[j].plot(t,tracked[:,j],color=ROBOT,label="G1")
            axes[j].set_ylabel(f"{label} (m)"); axes[j].legend(fontsize=8)
        axes[3].plot(t,err,color=ROBOT); axes[3].set_ylabel("3D position\nerror (m)")
        axes[4].plot(t,vel_err,color=ROBOT); axes[4].set_ylabel("3D velocity\nerror (m/s)")
        axes[4].set_xlabel("Time (s)")
        for ax in axes: ax.grid(alpha=.2)
        fig.suptitle(f"{sid} | root tracking after fixed GMR scale and first-frame origin alignment")
        save(fig,out/"figures/per_clip"/f"{sid}_B_root_tracking")

        feet_h=contact["foot_positions_m"]
        soles=com["sole_height_m"]
        ground=contact["ground_height_m"]
        floor=float(com["floor_z_m"])
        stance=contact["stance"].astype(bool)
        robot_feet=r["foot_positions_m"]
        hv=np.linalg.norm(derivative(feet_h,fps,indices,valid)[:,:,:2],axis=-1)
        robv=np.linalg.norm(derivative(robot_feet,fps,indices,valid)[:,:,:2],axis=-1)
        hpair=np.full((len(t),2),np.nan)
        rpair=np.full((len(t),2),np.nan)
        pairs=stance[1:]&stance[:-1]&valid[1:,None]&valid[:-1,None]
        hstep=np.linalg.norm(np.diff(feet_h[:,:,:2],axis=0),axis=-1)*fps
        rstep=np.linalg.norm(np.diff(robot_feet[:,:,:2],axis=0),axis=-1)*fps
        hpair[1:][pairs]=hstep[pairs]
        rpair[1:][pairs]=rstep[pairs]
        depth=np.maximum(floor-soles,0)
        fig,axes=plt.subplots(5,1,figsize=(11,11),sharex=True,layout="constrained")
        for side,style,label in ((0,"-","left"),(1,"--","right")):
            axes[0].plot(t,feet_h[:,side,2],color=HUMAN,linestyle=style,label=f"human {label} foot joint")
            axes[1].plot(t,soles[:,side],color=ROBOT,linestyle=style,label=f"G1 {label} support")
            axes[2].plot(t,hv[:,side],color=HUMAN,linestyle=style,label=f"human {label}")
            axes[2].plot(t,robv[:,side],color=ROBOT,linestyle=style,label=f"G1 {label}")
            axes[3].step(t,stance[:,side].astype(float)+side*1.2,color=HUMAN,linestyle=style,where="mid",label=f"{label} GT contact")
            axes[3].plot(t,hpair[:,side]+side*1.2,color=SCALED,linestyle=style,alpha=.8,label=f"human {label} stance speed")
            axes[3].plot(t,rpair[:,side]+side*1.2,color=ROBOT,linestyle=style,alpha=.8,label=f"G1 {label} stance speed")
            axes[4].plot(t,depth[:,side],color=ROBOT,linestyle=style,label=f"{label} penetration")
        axes[0].plot(t,ground,color="black",linestyle=":",label="human estimated ground")
        axes[1].axhline(floor,color="black",linestyle=":",label="G1 model plane")
        for ax,ylabel in zip(axes,("Human Z (m)","G1 Z (m)","Horizontal speed (m/s)",
                                   "Mask / stance speed (m/s)","Penetration (m)")):
            ax.set_ylabel(ylabel); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=3,loc="upper right")
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(f"{sid} | canonical GT contacts on both human and robot")
        save(fig,out/"figures/per_clip"/f"{sid}_C_contact_sliding")

        q=r["joint_pos_rad"]
        unwrapped=np.unwrap(q,axis=0)
        qv=derivative(unwrapped,fps,indices,valid)
        qa=dyn["acceleration_radps2"]
        qj=dyn["jerk_radps3"]
        def joint_rms(a):
            counts=np.isfinite(a).sum(axis=1)
            values=np.sqrt(np.nansum(a*a,axis=1)/np.maximum(counts,1))
            values[counts==0]=np.nan
            return values
        limits=r["joint_limits_rad"]
        limited=r["joint_limited"].astype(bool)
        violation=((q<limits[:,0]-1e-5)|(q>limits[:,1]+1e-5))&limited
        fig,axes=plt.subplots(5,1,figsize=(11,11),sharex=True,layout="constrained")
        for ax,series,ylabel in zip(axes[:3],(joint_rms(qv),joint_rms(qa),joint_rms(qj)),
                                   ("Joint vel RMS (rad/s)","Joint accel RMS (rad/s²)","Joint jerk RMS (rad/s³)")):
            ax.plot(t,series,color=ROBOT); ax.set_ylabel(ylabel)
        axes[3].plot(t,com["com_m"][:,2]-com["com_m"][0,2],color=SCALED,label="COM relative Z")
        axes[3].plot(t,com["com_m"][:,0]-com["com_m"][0,0],color=ROBOT,label="COM relative X")
        axes[3].plot(t,com["com_m"][:,1]-com["com_m"][0,1],color=HUMAN,label="COM relative Y")
        axes[3].set_ylabel("COM displacement (m)"); axes[3].legend(fontsize=8)
        axes[4].step(t,violation.sum(axis=1),where="mid",color="black")
        axes[4].set_ylabel("Joint-limit\nviolations"); axes[4].set_xlabel("Time (s)")
        for ax in axes: ax.grid(alpha=.2)
        fig.suptitle(f"{sid} | mass-weighted COM; no motion smoothing")
        save(fig,out/"figures/per_clip"/f"{sid}_D_robot_statistics")


def aggregate_plot(out, name, ids, series, labels, ylabel, sort_by=None, line=None):
    order=np.argsort(sort_by if sort_by is not None else series[0])
    x=np.arange(len(ids))
    fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
    width=.8/len(series)
    for j,(values,label) in enumerate(zip(series,labels)):
        ax.bar(x+(j-(len(series)-1)/2)*width,np.asarray(values)[order],width,
               label=label,color=(HUMAN,ROBOT,SCALED,"#756bb1")[j%4])
    if line is not None: ax.axhline(line,color="black",linestyle=":",label=f"reference {line:g}")
    ax.set(xticks=x,xticklabels=np.asarray(ids)[order],ylabel=ylabel)
    ax.tick_params(axis="x",rotation=60)
    ax.grid(axis="y",alpha=.2); ax.legend(fontsize=8)
    save(fig,out/"figures/aggregate"/name)


def aggregate(out):
    m=out/"metrics"
    root=rows(m/"root_comparison_per_clip.csv")
    r={x["sequence_id"]:x for x in rows(m/"robot_per_clip.csv")}
    c={x["sequence_id"]:x for x in rows(m/"contact_per_clip.csv")}
    ids=[x["sequence_id"] for x in root]
    get=lambda table,key:[float(table[sid][key]) for sid in ids]
    rootmap={x["sequence_id"]:x for x in root}
    aggregate_plot(out,"root_rmse",ids,[get(rootmap,"root_rmse_raw_m"),
        get(rootmap,"root_rmse_scale_corrected_m")],["raw 3D","scale-corrected 3D"],"Root RMSE (m)")
    aggregate_plot(out,"root_path_ratio",ids,[get(rootmap,"root_path_ratio")],
        ["G1 / human"],"Root path-length ratio",line=.9)
    aggregate_plot(out,"root_velocity_rmse",ids,[get(rootmap,"root_velocity_rmse_raw_mps"),
        get(rootmap,"root_velocity_rmse_scale_corrected_mps")],["raw 3D","scale-corrected 3D"],"Root velocity RMSE (m/s)")
    aggregate_plot(out,"foot_sliding",ids,[get(c,"human_sliding_mps"),get(c,"robot_sliding_mps")],
        ["human","G1"],"Expected-stance horizontal sliding (m/s)")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,key,ylabel in zip(axes,("joint_accel_rms_radps2","joint_jerk_rms_radps3"),
                            ("Joint acceleration RMS (rad/s²)","Joint jerk RMS (rad/s³)")):
        vals=np.asarray(get(r,key))
        ax.boxplot(vals,positions=[0],widths=.45)
        ax.scatter(np.linspace(-.14,.14,len(vals)),vals,color=ROBOT,s=20,zorder=3)
        ax.set(xticks=[0],xticklabels=["18 clips"],ylabel=ylabel)
        ax.grid(axis="y",alpha=.2)
    save(fig,out/"figures/aggregate/joint_dynamics_distribution")
    aggregate_plot(out,"contact_coverage",ids,[get(c,"left_contact_fraction"),
        get(c,"right_contact_fraction"),get(c,"flight_fraction")],
        ["left contact","right contact","heuristic flight"],"Fraction of valid frames")
    aggregate_plot(out,"ground_penetration_frequency",ids,[get(r,"foot_penetration_fraction")],
        ["foot-frame fraction"],"Penetration frequency",sort_by=get(r,"foot_penetration_fraction"))
    aggregate_plot(out,"ground_penetration_depth",ids,[get(r,"foot_penetration_max_m")],
        ["maximum"],"Maximum collision-sphere penetration (m)",sort_by=get(r,"foot_penetration_max_m"))
    aggregate_plot(out,"com_vertical_variation",ids,[get(r,"com_vertical_range_m")],
        ["COM Z range"],"Mass-weighted COM vertical range (m)",sort_by=get(r,"com_vertical_range_m"))
    sensitivity=rows(m/"contact_sensitivity.csv")
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for sid in SIX:
        selected=[x for x in sensitivity if x["sequence_id"]==sid]
        ax.plot([float(x["speed_threshold_mps"]) for x in selected],
                [float(x["flight_fraction"]) for x in selected],"o-",label=sid)
    ax.set(xlabel="3D foot-speed threshold (m/s)",ylabel="Heuristic flight fraction",
           title="Contact sensitivity across six high-flight clips",ylim=(0,1))
    ax.grid(alpha=.2); ax.legend(ncol=2)
    save(fig,out/"figures/aggregate/contact_threshold_sensitivity")
    for sid in SIX:
        selected=[x for x in sensitivity if x["sequence_id"]==sid]
        thresholds=[float(x["speed_threshold_mps"]) for x in selected]
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
        for ax,keys,labels,ylabel in (
            (axes[0,0],("left_contact_fraction","right_contact_fraction","single_support_fraction","double_support_fraction","flight_fraction"),
             ("left","right","single","double","flight"),"Frame fraction"),
            (axes[0,1],("contact_duration_mean_s","valid_stance_transitions"),("bout mean (s)","transitions"),"Duration / count"),
            (axes[1,0],("human_sliding_mps","robot_sliding_mps"),("human","G1"),"Stance sliding (m/s)"),
            (axes[1,1],("valid_stance_frames",),("stance foot-frames",),"Count")):
            for key,label in zip(keys,labels):
                ax.plot(thresholds,[float(x[key]) for x in selected],"o-",label=label)
            ax.set(xlabel="3D speed threshold (m/s)",ylabel=ylabel)
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle(f"{sid} | detector sensitivity; 0.3 m/s is canonical")
        save(fig,out/"figures/contact_sensitivity"/sid)


def ground_failure(out,base):
    for sid in ("P8_67","P0_09"):
        with np.load(PROJECT/"outputs/gt_human"/f"{sid}.npz",allow_pickle=False) as h, \
             np.load(PROJECT/"outputs/gt_g1"/f"{sid}.npz",allow_pickle=False) as r, \
             np.load(base/"diagnostics/com"/f"{sid}.npz",allow_pickle=False) as com, \
             np.load(base/"diagnostics/contact"/f"{sid}.npz",allow_pickle=False) as contact:
            t=h["frame_indices"]/float(h["fps"])
            names=list(h["joint_names"].astype(str))
            feet=h["joints_m"][:,[names.index("left_foot"),names.index("right_foot")]]
            soles=com["sole_height_m"]
            floor=float(com["floor_z_m"])
            depth=np.maximum(floor-soles,0)
            fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True,layout="constrained")
            axes[0].plot(t,h["root_pos_m"][:,2],color=HUMAN,label="human root Z, world")
            axes[0].plot(t,r["root_pos_m"][:,2],color=ROBOT,label="G1 root Z, model")
            axes[0].plot(t,com["com_m"][:,2],color=SCALED,label="G1 physical COM Z")
            for side,style,label in ((0,"-","left"),(1,"--","right")):
                axes[1].plot(t,feet[:,side,2],color=HUMAN,linestyle=style,label=f"human {label} foot joint")
                axes[2].plot(t,soles[:,side],color=ROBOT,linestyle=style,label=f"G1 {label} support")
                axes[3].plot(t,depth[:,side],color=ROBOT,linestyle=style,label=f"{label} penetration")
            axes[1].plot(t,contact["ground_height_m"],"k:",label="estimated human ground")
            axes[2].axhline(floor,color="black",linestyle=":",label="G1 ground plane")
            for ax,ylabel in zip(axes,("Root / COM Z (m)","Human foot Z (m)",
                                       "G1 support Z (m)","Penetration (m)")):
                ax.set_ylabel(ylabel); ax.legend(fontsize=8,ncol=3); ax.grid(alpha=.2)
            axes[-1].set_xlabel("Time (s)")
            fig.suptitle(f"{sid} | vertical ground-reference diagnostic; saved motion unchanged")
            save(fig,out/"figures/failure_analysis"/f"{sid}_vertical_reference")


def video_sheets(out):
    root=PROJECT.parent/"EMDB"
    records=[]
    for sid in SIX:
        participant,seq=sid.split("_")
        matches=sorted((root/participant).glob(f"{int(seq):02d}_*/*video.mp4"))
        if not matches:
            records.append(dict(sequence_id=sid,video_path="",status="unavailable"))
            continue
        path=matches[0]
        cap=cv2.VideoCapture(str(path))
        video_fps=float(cap.get(cv2.CAP_PROP_FPS))
        frames=[]
        chosen=[15,75,135,195,255]
        for index in chosen:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,bgr=cap.read()
            if ok: frames.append((index,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
        cap.release()
        if not frames:
            records.append(dict(sequence_id=sid,video_path=str(path),status="decode_failed"))
            continue
        fig,axes=plt.subplots(1,len(frames),figsize=(15,4),layout="constrained")
        for ax,(index,frame) in zip(np.atleast_1d(axes),frames):
            ax.imshow(frame)
            ax.set_title(f"source frame {index}\n{index/video_fps:.2f} s")
            ax.axis("off")
        fig.suptitle(f"{sid} | original EMDB video samples; visual contact inspection")
        save(fig,out/"figures/contact_sensitivity/source_video"/sid)
        records.append(dict(sequence_id=sid,video_path=str(path),video_fps=video_fps,
                            inspected_frame_indices=";".join(map(str,[x[0] for x in frames])),status="decoded"))
    with (out/"metrics/source_video_inspection.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader(); writer.writerows(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=PROJECT/"results/evaluation/b0_v2_3")
    parser.add_argument("--output",type=Path,default=PROJECT/"results/evaluation/b0_v2_4")
    args=parser.parse_args()
    base,out=args.base.resolve(),args.output.resolve()
    root={x["sequence_id"]:x for x in rows(out/"metrics/root_comparison_per_clip.csv")}
    robot={x["sequence_id"]:x for x in rows(out/"metrics/robot_per_clip.csv")}
    for sid in root:
        plot_clip(sid,base,out,root[sid],robot[sid])
        print(f"plotted {sid}",flush=True)
    aggregate(out)
    ground_failure(out,base)
    video_sheets(out)
    print("finished per-clip, aggregate, sensitivity, failure, and video figures",flush=True)


if __name__=="__main__":
    main()
