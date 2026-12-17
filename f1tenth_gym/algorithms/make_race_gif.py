# Makes docs/race.gif. Run from f1tenth_gym/algorithms.
# Runs trained PPO (learned steering + Pure Pursuit speed) and plain Pure Pursuit; record lines and sim lap times.
import sys, yaml, numpy as np, gym
from argparse import Namespace
sys.argv=[sys.argv[0]]
from stable_baselines3 import PPO
import eval_ppo
from purepursuit import PurePursuitPlanner
from f110_gym.envs.base_classes import Integrator
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image

def run_ppo(model_path):
    env = eval_ppo.make_env("example"); model = PPO.load(model_path)
    obs = env.reset(); xs=[];ys=[];vs=[]; done=False; laps=[]; prev=0
    while not done:
        a,_ = model.predict(obs, deterministic=True); obs,r,done,info = env.step(a); o=env.obs
        xs.append(o['poses_x'][0]); ys.append(o['poses_y'][0]); vs.append(o['linear_vels_x'][0])
        if int(o['lap_counts'][0])>prev: prev=int(o['lap_counts'][0]); laps.append(float(o['lap_times'][0]))
    return np.array(xs),np.array(ys),np.array(vs),laps,bool(o['collisions'][0])

def run_pp():
    with open("../f1tenth_racetracks/example/config_example_map.yaml") as f: conf=Namespace(**yaml.safe_load(f))
    conf.map_path="../f1tenth_racetracks/example/example_map"; conf.wpt_path="../f1tenth_racetracks/example/example_waypoints.csv"
    env=gym.make("f110_gym:f110-v0",map=conf.map_path,map_ext=conf.map_ext,num_agents=1,timestep=0.01,integrator=Integrator.RK4)
    pl=PurePursuitPlanner(conf,eval_ppo.WHEELBASE)
    o,*_=env.reset(np.array([[conf.sx,conf.sy,conf.stheta]])); done=False; xs=[];ys=[];laps=[];prev=0
    while not done:
        sp,st=pl.plan(o['poses_x'][0],o['poses_y'][0],o['poses_theta'][0],conf.tlad,conf.vgain)
        o,_,done,_=env.step(np.array([[st,min(sp,eval_ppo.MAX_SPEED)]]))
        xs.append(o['poses_x'][0]); ys.append(o['poses_y'][0])
        if int(o['lap_counts'][0])>prev: prev=int(o['lap_counts'][0]); laps.append(float(o['lap_times'][0]))
    return np.array(xs),np.array(ys),laps,bool(o['collisions'][0])

model="./models/ppo_model_BASELINE.zip"
px,py,pv,plaps,pcr=run_ppo(model); qx,qy,qlaps,qcr=run_pp()
print("PPO laps",plaps,"crash",pcr,"| PP laps",qlaps,"crash",qcr)
m=yaml.safe_load(open("../f1tenth_racetracks/example/example_map.yaml")); img=np.array(Image.open("../f1tenth_racetracks/example/example_map.png").convert("L"))
res=m['resolution']; ox,oy=m['origin'][:2]; h,w=img.shape
from matplotlib.animation import FuncAnimation, PillowWriter
n=min(len(px),len(qx)); idx=list(range(0,n,25))+[n-1]
fig,ax=plt.subplots(figsize=(6,4.4),dpi=90)
ax.imshow(img,cmap="gray",extent=[ox,ox+w*res,oy,oy+h*res],alpha=0.35)
pad=3; ax.set_xlim(px.min()-pad,px.max()+pad); ax.set_ylim(py.min()-pad,py.max()+pad)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
trail,=ax.plot([],[],color="#d62728",lw=1.5)
pd_,=ax.plot([],[],"o",color="#d62728",ms=7)
txt=ax.text(0.02,0.97,"",transform=ax.transAxes,va="top",fontsize=9,family="monospace")
def upd(k):
    i=idx[k]; trail.set_data(px[max(0,i-300):i+1],py[max(0,i-300):i+1]); pd_.set_data([px[i]],[py[i]]);
    txt.set_text(f"PPO agent  t = {i*0.01:5.2f} s\nlap 1: {plaps[0]:.2f} s (Pure Pursuit {qlaps[0]:.2f} s)" if i*0.01>=plaps[0] else f"PPO agent  t = {i*0.01:5.2f} s")
    return trail,pd_,txt
fig.tight_layout()
FuncAnimation(fig,upd,frames=len(idx),blit=True).save("../../docs/race.gif",writer=PillowWriter(fps=16))
