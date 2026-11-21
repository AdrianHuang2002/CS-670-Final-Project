#!/usr/bin/env python3
"""Plot saved B0 diagnostics using the existing cs670_eval environment."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/evaluation/b0_v2_3")
    args = parser.parse_args()
    out = args.output.resolve()
    for path in sorted((out / "diagnostics/contact").glob("*.npz")):
        sid = path.stem
        with np.load(path, allow_pickle=False) as d:
            idx, fps = d["frame_indices"], float(d["fps"])
            t = idx / fps
            feet, stance, ground = d["foot_positions_m"], d["stance"], d["ground_height_m"]
            velocity = np.gradient(feet, 1/fps, axis=0)
            fig, axes = plt.subplots(4,1,figsize=(11,9),sharex=True,layout="constrained")
            for side,color in enumerate(("#2166ac","#b2182b")):
                label=("left","right")[side]
                axes[0].plot(t,feet[:,side,2],color=color,label=label)
                axes[1].plot(t,np.linalg.norm(velocity[:,side,:2],axis=1),color=color,label=label)
                axes[2].plot(t,velocity[:,side,2],color=color,label=label)
                axes[3].step(t,stance[:,side].astype(float)+side*1.2,where="mid",color=color,label=label)
            axes[0].plot(t,ground,"k--",label="estimated ground")
            axes[0].plot(t,ground+float(d["height_threshold_m"]),"k:",label="height threshold")
            axes[1].axhline(float(d["speed_threshold_mps"]),color="k",linestyle=":",label="3D speed threshold")
            flight=~stance.any(axis=1)
            for start,end in zip(np.flatnonzero(flight & ~np.r_[False,flight[:-1]]),
                                 np.flatnonzero(flight & ~np.r_[flight[1:],False])):
                for ax in axes:
                    ax.axvspan(t[start],t[end]+1/fps,color="gray",alpha=.12)
            for ax,ylabel in zip(axes,("Foot joint height (m)","Horizontal speed (m/s)",
                                       "Vertical speed (m/s)","GT contact mask")):
                ax.set_ylabel(ylabel); ax.grid(alpha=.2); ax.legend(fontsize=8,ncol=2)
            axes[-1].set_xlabel("Time (s); gray = heuristic flight")
            fig.suptitle(f"{sid}: GT contact diagnostic")
            save(fig,out/"diagnostics/contact"/f"{sid}.png")
        with np.load(out/"diagnostics/root_trajectory"/f"{sid}.npz",allow_pickle=False) as d:
            h,r,s=d["human_root_m"],d["robot_root_m"],float(d["scale"])
            fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
            ax.plot(*(h[:,:2]-h[0,:2]).T,label="human")
            ax.plot(*(r[:,:2]-r[0,:2]).T,label="G1")
            ax.plot(*(s*(h[:,:2]-h[0,:2])).T,label=f"human × {s:.2f}")
            ax.set(xlabel="Origin-aligned X (m)",ylabel="Origin-aligned Y (m)",title=f"{sid}: root trajectory")
            ax.axis("equal"); ax.grid(alpha=.2); ax.legend()
            save(fig,out/"diagnostics/root_trajectory"/f"{sid}.png")
        with np.load(out/"diagnostics/joint_dynamics"/f"{sid}.npz",allow_pickle=False) as d:
            t=d["frame_indices"]/float(d["fps"])
            a,j=d["acceleration_radps2"],d["jerk_radps3"]
            fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True,layout="constrained")
            axes[0].plot(t,np.nanmedian(np.abs(a),axis=1)); axes[0].set_ylabel("Median |accel| (rad/s²)")
            axes[1].plot(t,np.nanmedian(np.abs(j),axis=1)); axes[1].set_ylabel("Median |jerk| (rad/s³)")
            axes[1].set_xlabel("Time (s)")
            for ax in axes: ax.grid(alpha=.2)
            fig.suptitle(f"{sid}: joint dynamics")
            save(fig,out/"diagnostics/joint_dynamics"/f"{sid}.png")
        with np.load(out/"diagnostics/com"/f"{sid}.npz",allow_pickle=False) as d:
            t=d["frame_indices"]/float(d["fps"])
            fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
            ax.plot(t,d["com_m"][:,2],label="mass-weighted COM")
            ax.plot(t,d["robot_root_m"][:,2],label="robot root")
            ax.set(xlabel="Time (s)",ylabel="Height (m)",title=f"{sid}: physical COM")
            ax.grid(alpha=.2); ax.legend()
            save(fig,out/"diagnostics/com"/f"{sid}.png")
        print(sid,flush=True)
    with (out/"metrics/root_comparison_per_clip.csv").open(newline="") as stream:
        root=list(csv.DictReader(stream))
    with (out/"metrics/contact_per_clip.csv").open(newline="") as stream:
        contact={row["sequence_id"]:row for row in csv.DictReader(stream)}
    with (out/"metrics/robot_per_clip.csv").open(newline="") as stream:
        robot={row["sequence_id"]:row for row in csv.DictReader(stream)}
    ids=[row["sequence_id"] for row in root]
    x=np.arange(len(ids))
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    ax.plot(x,[float(row["root_rmse_raw_m"]) for row in root],"o-",label="raw")
    ax.plot(x,[float(row["root_rmse_scale_corrected_m"]) for row in root],"o-",label="GMR scale corrected")
    ax.set(xticks=x,xticklabels=ids,ylabel="Origin-aligned root RMSE (m)",title="B0 root trajectory errors")
    ax.tick_params(axis="x",rotation=60); ax.grid(alpha=.2); ax.legend()
    save(fig,out/"figures/root_rmse_by_clip.png")
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    ax.bar(x,[float(contact[sid]["flight_fraction"]) for sid in ids],color="#ad8d53",label="heuristic flight")
    ax.plot(x,[float(contact[sid]["left_contact_fraction"]) for sid in ids],"o-",label="left contact")
    ax.plot(x,[float(contact[sid]["right_contact_fraction"]) for sid in ids],"o-",label="right contact")
    ax.set(xticks=x,xticklabels=ids,ylabel="Fraction of valid frames",title="B0 GT-derived contact coverage",ylim=(0,1))
    ax.tick_params(axis="x",rotation=60); ax.grid(axis="y",alpha=.2); ax.legend()
    save(fig,out/"figures/contact_coverage_by_clip.png")
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    axes[0].bar(x,[float(robot[sid]["joint_jerk_rms_radps3"]) for sid in ids],color="#756bb1")
    axes[0].set_ylabel("Joint jerk RMS (rad/s³)")
    axes[1].bar(x,[float(robot[sid]["foot_penetration_max_m"]) for sid in ids],color="#cb181d")
    axes[1].set(ylabel="Maximum foot penetration (m)",xticks=x,xticklabels=ids)
    axes[1].tick_params(axis="x",rotation=60)
    for ax in axes: ax.grid(axis="y",alpha=.2)
    fig.suptitle("B0 robot dynamics and floor penetration")
    save(fig,out/"figures/robot_quality_by_clip.png")


if __name__ == "__main__":
    main()
