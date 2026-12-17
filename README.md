# Autonomous Racing with Reinforcement Learning

My BSc final-year project at King's College London (2025). I trained PPO and SAC agents to steer a race car in the [F1TENTH](https://f1tenth.org) simulator and compared them with Pure Pursuit, a classical path-following controller.

![PPO agent driving two laps](docs/race.gif)

## Result

The trained PPO agent drives two full laps with no crash. Its first lap is 0.04 s faster than Pure Pursuit on the same track:

| Controller | Lap 1 | Two laps | Crash |
|---|---|---|---|
| PPO steering + Pure Pursuit speed | 20.17 s | 39.90 s | no |
| Pure Pursuit only | 20.21 s | 39.97 s | no |

Both cars are capped at 8 m/s. With the cap raised to 9 m/s, the PPO agent's lap drops to 18.5 s.

## How it works

- **Split control.** The agent learns the steering. Pure Pursuit sets the speed.
- **Custom Gym wrappers** turn the simulator state into a small observation: position, heading, speed and angle error to the racing line.
- **Reward** = speed + progress along the track + staying alive + lap bonus − crash penalty − angle error − jerky steering. I trained versions with each term removed to see what each one does (`f1tenth_gym/algorithms/models/`).
- **Stack:** Python, Stable-Baselines3 (PPO, SAC), Gym, F1TENTH simulator.

## Limits

- One track only. The agent has not been tested on unseen tracks.
- In head-to-head races against a Pure Pursuit car, the RL car crashed in most of the saved runs, and those scripts time laps with the wall clock, not simulator time. The table above uses simulator time from single-car runs.

## Run it

Python 3.8. `gym==0.19.0` needs an old setuptools to install.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install "setuptools==65.5.0" "wheel==0.38.4"
pip install --no-build-isolation -e f1tenth_gym
cd f1tenth_gym/algorithms
python eval_ppo.py                  # evaluate the trained PPO model
python train_ppo.py                 # train PPO (train_sac.py for SAC)
python run_multi_agent.py --model-type PPO   # head-to-head against Pure Pursuit
python make_race_gif.py             # rebuild docs/race.gif and print lap times
```
