import random

import pygame

import pymunk
import pymunk.pygame_util
from pymunk import Vec2d
import gymnasium as gym
from stable_baselines3.common.env_checker import check_env
from gymnasium import spaces
from math import sqrt
import numpy as np
from time import sleep

class Env(gym.Env):
    INIT_BALL_N = 10
    MAX_DIST = 9999.0
    MAX_TIMESTEP = 70
    def addBall(self):
        mass = 1
        radius = random.randint(5, 25)
        inertia = pymunk.moment_for_circle(mass, 0, radius, (0, 0))
        body = pymunk.Body(mass, inertia)
        x = random.randint(200, 350)
        body.position = x, 200
        shape = pymunk.Circle(body, radius, (0, 0))
        shape.elasticity = 0.95
        self.space.add(body, shape)
        self.balls.append(body)

    def dist_to_hole(self, ball):
        hole_x, hole_y = 200, 550
        return sqrt((ball.position.x - hole_x)**2 + (ball.position.y - hole_y)**2)
    def _get_obs(self):
        ball_distances = [self.dist_to_hole(self.balls[ball_i]) if ball_i < len(self.balls) else self.MAX_DIST for ball_i in range(self.INIT_BALL_N)]
        hor_flipper_x = (self.hor_flipper_body.position[0]-self.init_hor_orig_x)/self.hor_range_len
        ver_flipper_y = (self.ver_flipper_body.position[1]-self.init_ver_orig_y)/self.ver_range_len
        return {"hor_flipper_x": np.array([hor_flipper_x]), \
                "ver_flipper_y": np.array([ver_flipper_y]), \
                "ball_distances": np.array(ball_distances)}

    def _get_info(self):
        ball_distances = [self.dist_to_hole(self.balls[ball_i]) if ball_i < len(self.balls) else self.MAX_DIST for ball_i in range(self.INIT_BALL_N)]
        hor_flipper_x = (self.hor_flipper_body.position[0]-self.init_hor_orig_x)/self.hor_range_len
        ver_flipper_y = (self.ver_flipper_body.position[1]-self.init_ver_orig_y)/self.ver_range_len
        return {"hor_flipper_x": np.array([hor_flipper_x]), \
                "ver_flipper_y": np.array([ver_flipper_y]), \
                "ball_distances": np.array([ball_distances]), \
                "env_timestep": np.array(self.env_timestep)}

    def setupPhysics(self):
        ### Physics stuff
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 900.0)

        ## Balls
        self.balls = []
        self.removed_ball_cnt = 0

        ### walls
        static_lines = [
            pymunk.Segment(self.space.static_body, (250, 500), (50, 50), 1.0),
            pymunk.Segment(self.space.static_body, (350, 500), (550, 50), 1.0),
            pymunk.Segment(self.space.static_body, (50, 50), (300, 0), 1.0),
            pymunk.Segment(self.space.static_body, (300, 0), (550, 50), 1.0),
        ]
        for line in static_lines:
            line.elasticity = 0.7
            line.group = 1
        self.space.add(*static_lines)

        hor_flipper_width, hor_flipper_height = 100, 40
        ver_flipper_width, ver_flipper_height = 40, 40
        hor_fp = [(hor_flipper_width//2, hor_flipper_height//2),\
                (hor_flipper_width//2, -hor_flipper_height//2),\
                (-hor_flipper_width//2, hor_flipper_height//2),\
                (-hor_flipper_width//2, -hor_flipper_height//2)]
        ver_fp = [(ver_flipper_width//2, ver_flipper_height//2),\
                (ver_flipper_width//2, -ver_flipper_height//2),\
                (-ver_flipper_width//2, ver_flipper_width//2),\
                (-ver_flipper_width//2, -ver_flipper_width//2)]
        mass = 100
        hor_moment = pymunk.moment_for_poly(mass, hor_fp)
        ver_moment = pymunk.moment_for_poly(mass, ver_fp)

        # horizontal flipper (open hole)
        self.hor_flipper_body = pymunk.Body(mass, hor_moment, body_type=pymunk.Body.KINEMATIC)
        self.hor_flipper_body.position = 450, 500
        hor_flipper_shape = pymunk.Poly(self.hor_flipper_body, hor_fp)
        self.space.add(self.hor_flipper_body, hor_flipper_shape)

        # vertical flipper (rearrange pills near hole)
        self.ver_flipper_body = pymunk.Body(mass, ver_moment, body_type=pymunk.Body.KINEMATIC)
        self.ver_flipper_body.position = 150, 500
        ver_flipper_shape = pymunk.Poly(self.ver_flipper_body, ver_fp)
        self.space.add(self.ver_flipper_body, ver_flipper_shape)

        # l_flipper_joint_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        # l_flipper_joint_body = pymunk.Segment(body = l_flipper_body, a = (150, 500), b = (150, 300), radius=10)
        
        hor_flipper_shape.group = ver_flipper_shape.group = 1
        hor_flipper_shape.elasticity = ver_flipper_shape.elasticity = 0.4

        self.hor_range_len = 100
        self.ver_range_len = 100
        self.init_hor_orig_x = 250
        self.init_ver_orig_y = 400
        self.hor_flipper_body.position = self.init_hor_orig_x, 500
        self.ver_flipper_body.position = 300, self.init_ver_orig_y
        self.removed_ball_cnt = 0
        self.prev_removed_ball_cnt = 0
        for i in range(self.INIT_BALL_N):
            self.addBall()


    def __init__(self, seed = None):
        self.env_timestep = 0
        self.observation_space = spaces.Dict(
            {
                "hor_flipper_x": spaces.Box(-1.0, 1.0, shape=(1, ), dtype=np.float64),
                "ver_flipper_y": spaces.Box(-1.0, 1.0, shape=(1, ), dtype=np.float64),
                # "image": spaces.Box(0.0, 1.0, shape=(1, ), dtype=float),
                "ball_distances": spaces.Box(0.0, self.MAX_DIST, shape=(self.INIT_BALL_N, ), dtype=np.float64)
            }
        )
        self.screen = pygame.display.set_mode((600, 600))
        self.draw_options = pymunk.pygame_util.DrawOptions(self.screen)
        self.action_space = spaces.Discrete(5)
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.setupPhysics()
        
    def getReward(self):
        if self.removed_ball_cnt == 0:
            return 0.0
        elif self.removed_ball_cnt == 1:
            if self.prev_removed_ball_cnt == 0:
                return 0.5
            else:
                # return 0.0
                return 0.5
        elif self.removed_ball_cnt > 1:
            if self.removed_ball_cnt > self.prev_removed_ball_cnt:
                return -1.5
            else:
                return -1.0
        else: # Hopefully this case is never reached
            return 0.0

    def step(self, action):
        if action == 0: # Do Nothing
            pass
        elif action == 1: # Move Horizontal flipper to the right
            if self.hor_flipper_body.position.x < self.init_hor_orig_x + self.hor_range_len/2:
                self.hor_flipper_body.position += (10, 0)
        elif action == 2: # Move Horizontal flipper to the left
            if self.hor_flipper_body.position.x > self.init_hor_orig_x - self.hor_range_len/2:
                self.hor_flipper_body.position -= (10, 0)
        elif action == 3: # Move Vertical flipper down 
            if self.ver_flipper_body.position.y < self.init_ver_orig_y + self.ver_range_len/2:
                self.ver_flipper_body.position += (0, 10)
        elif action == 4: # Move Vertical flipper up
            if self.ver_flipper_body.position.y > self.init_ver_orig_y - self.ver_range_len/2:
                self.ver_flipper_body.position -= (0, 10)

        self.prev_removed_ball_cnt = self.removed_ball_cnt
        ### Remove any balls outside
        to_remove = []
        for ball in self.balls:
            if ball.position[1] > 550:
                to_remove.append(ball)

        for ball in to_remove:
            self.space.remove(ball)
            self.balls.remove(ball)
            self.removed_ball_cnt+=1

        ### Update physics
        dt = 1.0 / 60.0 / 5.0
        for x in range(5):
            self.space.step(dt)

        truncated = False
        done = False
        self.env_timestep+=1
        if self.env_timestep > self.MAX_TIMESTEP:
            done = True

        obs = self._get_obs()
        info = self._get_info()
        reward = self.getReward()
        return obs, reward, done, truncated, info

    def reset(self, seed=None, options=None):
        if seed is not None:
            random.seed(seed)
        self.env_timestep = 0
        self.setupPhysics()

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def render(self):
        self.screen.fill(pygame.Color("white"))
        self.space.debug_draw(self.draw_options)
        pygame.display.flip()

if __name__ == "__main__":
    env = Env()
    check_env(env)
    env.reset()
    for _ in range(1000):
        obs, reward, done, _, info = env.step(0)
        print('info: ', info)
        print('reward: ', reward)
        env.render()
        sleep(0.1)
