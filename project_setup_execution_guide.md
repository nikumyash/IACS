# Project Setup & Run Scripts (Linux)

## 1. Environment Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy matplotlib torch gymnasium stable-baselines3

```

## 2. Step-by-Step Execution

```
# 1. Train BD3QN
python train_bd3qn.py --episodes 400 --sim-time 30.0 --save-path bd3qn_3gpp_inf_dh

# 2. Train Gated-DQN
python train.py --episodes 400 --sim-time 30.0 --save-path dqn_3gpp_inf_dh

# 3. Evaluate (BD3QN, Gated-DQN, MAB-UCB, Static, Random)
python eval.py --model-path bd3qn_3gpp_inf_dh.pt --dqn-path dqn_3gpp_inf_dh.zip --episodes 50 --sim-time 900.0 --emi-mode mixed

```

## 3. One-Click Run Script (`run.sh`)

```
#!/usr/bin/env bash
set -e

python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip numpy matplotlib torch gymnasium stable-baselines3

python train_bd3qn.py --episodes 400 --sim-time 6.0 --save-path bd3qn_3gpp_inf_dh
python train.py --episodes 400 --sim-time 6.0 --save-path dqn_3gpp_inf_dh
python eval.py --model-path bd3qn_3gpp_inf_dh.pt --dqn-path dqn_3gpp_inf_dh.zip --episodes 50 --sim-time 6.0 --emi-mode mixed

```