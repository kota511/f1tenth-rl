# Autonomous Racing with Reinforcement Learning

My BSc final-year project at King's College London (2025). I trained PPO and SAC agents to steer a race car in the [F1TENTH](https://f1tenth.org) simulator and compared them with Pure Pursuit, a classical path-following controller.

![PPO agent driving two laps](docs/race.gif)

## Result

Over 10 test runs each, both RL agents finished every lap with no crash and lapped 0.04 s faster than Pure Pursuit. All cars are capped at 8 m/s.

| Controller | Lap time | Crashes |
|---|---|---|
| PPO steering + Pure Pursuit speed | 20.17 s | 0 of 10 |
| SAC steering + Pure Pursuit speed | 20.17 s | 0 of 10 |
| Pure Pursuit only | 20.21 s | 0 of 10 |

**Which reward terms matter.** I retrained each agent with one reward term removed. Without the angle penalty, both PPO and SAC crashed in every run. Without the crash penalty, both still finished every run. SAC also crashed in every run without the steering-smoothness term; PPO did not.

## How it works

- **Split control.** The agent learns the steering. Pure Pursuit sets the speed.
- **Custom Gym wrappers** turn the simulator state into a small observation: position, heading, speed and angle error to the racing line.
- **Reward** = speed + progress along the track + staying alive + lap bonus − crash penalty − angle error − jerky steering.
- **Stack:** Python, Stable-Baselines3 (PPO, SAC), Gym, F1TENTH simulator.

## Limits

- One track only. The agent has not been tested on unseen tracks.
- Speed comes from Pure Pursuit, so the agents only change the steering.

## Run it

Python 3.8. `gym==0.19.0` needs an old setuptools to install.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install "setuptools==65.5.0" "wheel==0.38.4"
pip install --no-build-isolation -e f1tenth_gym
cd f1tenth_gym/algorithms
python eval_ppo.py                  # evaluate the trained PPO model
python train_ppo.py                 # train PPO (train_sac.py for SAC)
python make_race_gif.py             # rebuild docs/race.gif
```
