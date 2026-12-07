import gymnasium as gymnasium
from imgEnv import ImgEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
import cv2
import os

def make_env(rank):
    def _init():
        env = Env(render_mode = 'rgb_array', map_seed=rank)
        env = Monitor(env)
        return env
    return _init

TRAIN_TIMESTEPS =  15_000_000
if __name__ == '__main__':
    log_dir = 'log/'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs('./tensorboard/', exist_ok=True)

    env = ImgEnv()
    check_env(env)

    # N_ENVS = 32 
    # vecEnv = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    # trainEnv = env
    # trainEnv = vecEnv
    testEnv = env

    model = PPO('MultiInputPolicy', testEnv, verbose=1, tensorboard_log='./log/')

    # checkpoint_callback = CheckpointCallback(save_freq=1_000_000, save_path'./log', name_prefix='flipper_PPO_model')
    # model.learn(total_timesteps=TRAIN_TIMESTEPS, callback=checkpoint_callback)
    # model.save('pillDispenserTrained.zip')
    model = PPO.load('pillDispenserImgTrained.zip')

    # vec_env = model.get_env()
    eval_env = ImgEnv(seed=99)
    obs, info = eval_env.reset()

    rewardSum = 0
    
    for i in range(1000):
        action, _state = model.predict(obs, deterministic=True)
        #print('action:',action)
        obs, reward, done, Truncated, info = eval_env.step(int(action))
        eval_env.render()
        print('obs:', obs)
        rewardSum += reward
        print('reward: ', reward)

        # print('done:', done)

        if done:
            print('done! rewardSum: ', rewardSum)
            rewardSum = 0
            eval_env.reset()
        img = eval_env.render()
        cv2.waitKey(10)
 

