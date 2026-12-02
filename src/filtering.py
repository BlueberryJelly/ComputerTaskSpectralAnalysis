"""Применение фильтра к временному ряду через спектр."""

import numpy as np

from src.dft import inverse, spectrum
from src.filters import TransferFunction


def sample_response(h: TransferFunction, n: int) -> np.ndarray:
    """Вычислить H(z_k) в точках z_k = exp(2*pi*i*k/N), k = 0..N-1."""
    return h.response(np.exp(2j * np.pi * np.arange(n) / n))


def apply_filter(series: np.ndarray, h: TransferFunction) -> np.ndarray:
    """Отфильтровать ряд: Y_k = H(z_k) * X_k, затем обратное ДПФ.

    :param series: одномерный массив исходного ряда
    :param h: передаточная функция фильтра
    :return: вещественный отфильтрованный ряд той же длины
    """
    return inverse(sample_response(h, series.size) * spectrum(series))
