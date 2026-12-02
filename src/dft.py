"""Полное комплексное ДПФ и обратное ДПФ (без FFT)."""

import numpy as np

from src.fourier import fourier_coefficients
from src.laurent import complex_coefficients


def spectrum(series: np.ndarray) -> np.ndarray:
    """Вычислить X_k = sum(x[j] * exp(-2*pi*i*k*j/N)) для k = 0..N-1.

    Это Z-преобразование ряда, вычисленное в точках z_k = exp(2*pi*i*k/N)
    единичной окружности. Связь с коэффициентами Фурье: X_k = N * c_k.

    :param series: одномерный массив временного ряда
    :return: комплексный массив длиной N
    """
    n = series.size
    return n * complex_coefficients(*fourier_coefficients(series, n - 1))


def inverse(spec: np.ndarray) -> np.ndarray:
    """Обратное ДПФ: x[n] = (1/N) * Re sum(X_k * exp(2*pi*i*k*n/N)).

    Берётся только вещественная часть, так как исходный сигнал вещественный.

    :param spec: комплексный спектр длиной N
    :return: вещественный временной ряд длиной N
    """
    n = spec.size
    k = np.arange(n)
    return (np.exp(2j * np.pi * np.outer(k, k) / n) @ spec).real / n
