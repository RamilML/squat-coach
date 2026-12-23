"""Проверка задания 1. Тесты менять не нужно, но читать их полезно."""

import math

from blunder_radar.labels import classify_move, parse_eval, win_percent


# Шаг 1: parse_eval


def test_parse_positive_and_negative():
    assert parse_eval("[%eval 0.17]") == 17
    assert parse_eval("[%eval -1.05]") == -105


def test_parse_ignores_other_tags():
    assert parse_eval("[%eval -0.44] [%clk 0:00:18]") == -44
    assert parse_eval("[%clk 0:00:18] [%eval 2.35]") == 235


def test_parse_returns_int_without_losing_a_centipawn():
    # Подсказка: посмотрите в консоли, чему равно 0.29 * 100
    result = parse_eval("[%eval 0.29]")
    assert result == 29
    assert isinstance(result, int)


def test_parse_mate():
    assert parse_eval("[%eval #4]") == 1000
    assert parse_eval("[%eval #-4]") == -1000


def test_parse_caps_large_values():
    assert parse_eval("[%eval 25.3]") == 1000
    assert parse_eval("[%eval -25.3]") == -1000


def test_parse_without_eval():
    assert parse_eval("") is None
    assert parse_eval("[%clk 0:00:18]") is None


def test_parse_zero_is_not_none():
    assert parse_eval("[%eval 0.0]") == 0


# Шаг 2: win_percent


def test_win_percent_equal_position():
    assert math.isclose(win_percent(0), 50.0)


def test_win_percent_known_value():
    assert math.isclose(win_percent(100), 59.1, abs_tol=0.05)


def test_win_percent_is_symmetric():
    assert math.isclose(win_percent(300) + win_percent(-300), 100.0)


# Шаг 3: classify_move. Числа взяты из реальных партий.


def test_classify_white_moves():
    assert classify_move(17, 18, white_to_move=True) == "ok"
    assert classify_move(70, 5, white_to_move=True) == "inaccuracy"
    assert classify_move(-59, -176, white_to_move=True) == "mistake"
    assert classify_move(-12, -315, white_to_move=True) == "blunder"


def test_classify_black_moves():
    # Для чёрных плохо, когда оценка растёт
    assert classify_move(-355, -135, white_to_move=False) == "blunder"
    assert classify_move(-121, 0, white_to_move=False) == "mistake"


def test_improvement_is_not_an_error():
    # Оценка изменилась сильно, но в пользу того, кто ходил
    assert classify_move(-300, 0, white_to_move=True) == "ok"
    assert classify_move(300, 0, white_to_move=False) == "ok"


def test_same_drop_matters_less_when_already_winning():
    # Потеря трёх пешек в равной позиции и в полностью выигранной
    assert classify_move(0, -300, white_to_move=True) == "blunder"
    assert classify_move(1000, 700, white_to_move=True) == "ok"
