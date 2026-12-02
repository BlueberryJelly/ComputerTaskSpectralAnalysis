"""Передаточные функции цифровых фильтров H(z) = P(z) / Q(z)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class TransferFunction:
    """Передаточная функция, заданная нулями и полюсами (старший коэффициент 1).

    Новый тип фильтра добавляется отдельной функцией-фабрикой, этот класс
    при этом не меняется.
    """

    zeros: np.ndarray
    poles: np.ndarray

    @property
    def numerator(self) -> np.ndarray:
        """Коэффициенты многочлена P(z) по убыванию степеней."""
        return np.real_if_close(np.poly(self.zeros))

    @property
    def denominator(self) -> np.ndarray:
        """Коэффициенты многочлена Q(z) по убыванию степеней."""
        return np.real_if_close(np.poly(self.poles))

    def response(self, z: np.ndarray) -> np.ndarray:
        """Вычислить H(z) в заданных точках комплексной плоскости."""
        return np.polyval(self.numerator, z) / np.polyval(self.denominator, z)

    def is_stable(self) -> bool:
        """Фильтр устойчив, если все полюса строго внутри единичного круга."""
        return bool(np.all(np.abs(self.poles) < 1))


def notch_filter(anomalies: Sequence[int], n: int, radius: float) -> TransferFunction:
    """Построить фильтр, подавляющий гармоники anomalies.

    Для каждой k: нули z0 = exp(2*pi*i*k/N) и сопряжённый, полюса r*z0 и r*conj(z0).

    :param anomalies: номера подавляемых гармоник, 0 < k < N/2
    :param n: длина временного ряда N
    :param radius: радиус полюсов r, 0 < r < 1
    :raises ValueError: если список пуст, k вне (0, N/2) или r вне (0, 1)
    :return: передаточная функция фильтра
    """
    if not anomalies:
        raise ValueError("Не указано ни одной аномальной частоты")
    if not all(0 < k < n / 2 for k in anomalies):
        raise ValueError("Номера гармоник должны лежать в интервале (0, N/2)")
    if not 0 < radius < 1:
        raise ValueError("Радиус полюсов должен лежать в интервале (0, 1)")
    z0 = np.exp(2j * np.pi * np.asarray(anomalies) / n)
    zeros = np.concatenate([z0, z0.conj()])
    return TransferFunction(zeros=zeros, poles=radius * zeros)
