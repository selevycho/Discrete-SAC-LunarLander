import torch
import numpy as np
import random
import gymnasium as gym
import os

SEED = 55
GRAVITY = -10.0
ISCONTINUOUS = False
ENV_NAME = "LunarLander-v3"

def set_seed(env, seed=55):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)   
    
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)        
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False                     
    env.reset(seed=seed)                   
    env.action_space.seed(seed)
    env.observation_space.seed(seed)



env = gym.make(ENV_NAME, continuous=ISCONTINUOUS, gravity=GRAVITY)
set_seed(env, SEED)