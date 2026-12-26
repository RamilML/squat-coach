import math

from squat_coach.counter import SquatCounter, joint_angle


def run(*angles, hold=8):
    """Держит каждый угол несколько кадров, как в настоящем видео."""
    counter = SquatCounter()
    for angle in angles:
        for _ in range(hold):
            counter.update(angle)
    return counter


def test_angle_of_straight_and_bent_leg():
    assert math.isclose(joint_angle((0, 0), (0, 1), (0, 2)), 180)
    assert math.isclose(joint_angle((1, 0), (0, 0), (0, 1)), 90)


def test_angle_does_not_depend_on_side():
    assert math.isclose(joint_angle((-1, 1), (0, 0), (-1, -1)), 90)
    assert math.isclose(joint_angle((1, 1), (0, 0), (1, -1)), 90)


def test_two_deep_squats():
    counter = run(175, 80, 175, 80, 175)
    assert (counter.good, counter.shallow) == (2, 0)


def test_shallow_squat_is_not_counted():
    counter = run(175, 125, 175)
    assert (counter.good, counter.shallow) == (0, 1)


def test_standing_and_small_moves_are_ignored():
    counter = run(175, 150, 175, 165, 175)
    assert (counter.good, counter.shallow) == (0, 0)


def test_pause_at_the_bottom_counts_once():
    counter = run(175, 80, 110, 80, 175)
    assert counter.good == 1


def test_one_noisy_frame_is_not_a_deep_squat():
    counter = run(175)
    counter.update(60)
    for _ in range(8):
        counter.update(175)
    assert counter.good == 0
