import random

import pygame

import pymunk
import pymunk.pygame_util
from pymunk import Vec2d
import gymnasium as gym


def main():
    pygame.init()
    screen = pygame.display.set_mode((600, 600))
    clock = pygame.time.Clock()
    running = True

    ### Physics stuff
    space = pymunk.Space()
    space.gravity = (0.0, 900.0)
    draw_options = pymunk.pygame_util.DrawOptions(screen)

    ## Balls
    balls = []

    ### walls
    static_lines = [
        pymunk.Segment(space.static_body, (250, 500), (50, 50), 1.0),
        pymunk.Segment(space.static_body, (350, 500), (550, 50), 1.0),
        pymunk.Segment(space.static_body, (50, 50), (300, 0), 1.0),
        pymunk.Segment(space.static_body, (300, 0), (550, 50), 1.0),
    ]
    for line in static_lines:
        line.elasticity = 0.7
        line.group = 1
    space.add(*static_lines)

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
    hor_flipper_body = pymunk.Body(mass, hor_moment, body_type=pymunk.Body.KINEMATIC)
    hor_flipper_body.position = 450, 500
    hor_flipper_shape = pymunk.Poly(hor_flipper_body, hor_fp)
    space.add(hor_flipper_body, hor_flipper_shape)

    # vertical flipper (rearrange pills near hole)
    ver_flipper_body = pymunk.Body(mass, ver_moment, body_type=pymunk.Body.KINEMATIC)
    ver_flipper_body.position = 150, 500
    ver_flipper_shape = pymunk.Poly(ver_flipper_body, ver_fp)
    space.add(ver_flipper_body, ver_flipper_shape)

    # l_flipper_joint_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    # l_flipper_joint_body = pymunk.Segment(body = l_flipper_body, a = (150, 500), b = (150, 300), radius=10)
    
    hor_flipper_shape.group = ver_flipper_shape.group = 1
    hor_flipper_shape.elasticity = ver_flipper_shape.elasticity = 0.4

    hor_range_len = 100
    ver_range_len = 100
    hor_orig_x = 250
    ver_orig_y = 400
    hor_flipper_body.position = hor_orig_x, 500
    ver_flipper_body.position = 300, ver_orig_y

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

            if event.type == pygame.KEYDOWN and event.key == pygame.K_j:
                if hor_flipper_body.position.x < hor_orig_x + hor_range_len/2:
                    hor_flipper_body.position += (10, 0)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_k:
                if hor_flipper_body.position.x > hor_orig_x - hor_range_len/2:
                    hor_flipper_body.position -= (10, 0)

            if event.type == pygame.KEYDOWN and event.key == pygame.K_f:
                if ver_flipper_body.position.y < ver_orig_y + ver_range_len/2:
                    ver_flipper_body.position += (0, 10)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_d:
                if ver_flipper_body.position.y > ver_orig_y - ver_range_len/2:
                    ver_flipper_body.position -= (0, 10)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_b:
                mass = 1
                radius = random.randint(5, 25)
                inertia = pymunk.moment_for_circle(mass, 0, radius, (0, 0))
                body = pymunk.Body(mass, inertia)
                x = random.randint(200, 350)
                body.position = x, 200
                shape = pymunk.Circle(body, radius, (0, 0))
                shape.elasticity = 0.95
                space.add(body, shape)
                balls.append(shape)

        ### Clear screen
        screen.fill(pygame.Color("white"))

        ### Draw stuff
        space.debug_draw(draw_options)

        # r_flipper_body.velocity = l_flipper_body.velocity = 0, 0

        ### Remove any balls outside
        to_remove = []
        for ball in balls:
            if ball.body.position.get_distance((300, 300)) > 1000:
                to_remove.append(ball)
            if ball.body.position[1] > 550:
                print('ball below hole!')
                to_remove.append(ball)

        for ball in to_remove:
            space.remove(ball)
            balls.remove(ball)

        ### Update physics
        dt = 1.0 / 60.0 / 5.0
        for x in range(5):
            space.step(dt)

        ### Flip screen
        pygame.display.flip()
        clock.tick(50)
        pygame.display.set_caption("fps: " + str(clock.get_fps()))


if __name__ == "__main__":
    main()
