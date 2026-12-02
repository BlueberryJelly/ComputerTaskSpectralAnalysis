"""Комплексные коэффициенты и ряд Лорана сигнала на единичной окружности."""

import numpy as np


def complex_coefficients(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Вычислить c_k = (a_k - i*b_k) / 2 для k >= 0 (при k = 0 это a_0 / 2).

    Коэффициенты при отрицательных k сопряжены: c_{-k} = conj(c_k).

    :param a: массив коэффициентов a_k
    :param b: массив коэффициентов b_k той же длины
    :return: комплексный массив c_k, k = 0..len(a)-1
    """
    return (a - 1j * b) / 2


def laurent_polynomial(c: np.ndarray, n: int, order: int) -> np.ndarray:
    """Вычислить сумму ряда Лорана c_0 + sum(c_k z^k + conj(c_k) z^-k), |k| <= order.

    Здесь z = exp(2*pi*i*t/N), t = 0..n-1. Так как c_{-k} = conj(c_k),
    сумма вещественна.

    :param c: комплексные коэффициенты c_k для k >= 0, длина >= order + 1
    :param n: длина результирующего временного ряда N
    :param order: число учитываемых гармоник
    :return: вещественный массив длиной n
    """
    harmonics = np.arange(1, order + 1)
    z_powers = np.exp(2j * np.pi * np.outer(harmonics, np.arange(n)) / n)
    return (c[0] + 2 * (c[1 : order + 1] @ z_powers)).real
