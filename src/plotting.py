"""Модуль для построения и сохранения графиков анализа трафика."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save_plot(path: Path) -> None:
    """Сохранить текущую фигуру в файл и закрыть её для освобождения памяти.

    :param path: файл для сохранения графика
    """
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_series(series: np.ndarray, path: Path) -> None:
    """Построить и сохранить график временного ряда.

    :param series: одномерный массив значений интенсивности трафика, пакетов/с
    :param path: файл для сохранения графика
    """
    plt.figure(figsize=(10, 4))
    plt.plot(series, lw=0.9)
    plt.title("Интенсивность трафика")
    plt.xlabel("временная точка")
    plt.ylabel("пакетов/с")
    plt.grid(alpha=0.3)
    _save_plot(path)


def plot_spectrum(
    amplitudes: np.ndarray, path: Path, title: str = "Амплитудный спектр"
) -> None:
    """Построить и сохранить гистограмму амплитудного спектра A_k для k = 1..K.

    Нулевая гармоника (постоянная составляющая при k=0) исключена из графика.

    :param amplitudes: массив амплитуд гармоник, где индекс 0 соответствует k=0
    :param path: файл для сохранения графика
    :param title: заголовок графика
    """
    plt.figure(figsize=(10, 4))
    k_values = np.arange(1, amplitudes.size)
    plt.bar(k_values, amplitudes[1:])
    plt.title(title)
    plt.xlabel("номер гармоники k")
    plt.ylabel("A_k")
    _save_plot(path)


def plot_approximation(
    series: np.ndarray, approx: np.ndarray, order: int, path: Path
) -> None:
    """Построить и сохранить график исходного ряда и его тригонометрического приближения.

    :param series: исходный одномерный массив временного ряда
    :param approx: массив значений приближения, тригонометрического многочлена
    :param order: порядок приближения, количество учитываемых гармоник K
    :param path: файл для сохранения графика
    """
    plt.figure(figsize=(10, 4))
    plt.plot(series, color="0.7", label="исходный ряд")
    plt.plot(approx, color="tab:red", label=f"K={order}")
    plt.title(f"Тригонометрический многочлен, K={order}")
    plt.xlabel("временная точка")
    plt.ylabel("пакетов/с")
    plt.legend()
    _save_plot(path)


def plot_pole_zero(zeros: np.ndarray, poles: np.ndarray, path: Path) -> None:
    """Построить и сохранить нули и полюса на плоскости с единичной окружностью.

    :param zeros: комплексные нули фильтра
    :param poles: комплексные полюса фильтра
    :param path: файл для сохранения графика
    """
    plt.figure(figsize=(6, 6))
    circle = np.exp(2j * np.pi * np.linspace(0, 1, 361))
    plt.plot(circle.real, circle.imag, color="0.5", label="|z| = 1")
    plt.scatter(
        zeros.real,
        zeros.imag,
        facecolors="none",
        edgecolors="tab:blue",
        s=90,
        label="нули",
    )
    plt.scatter(
        poles.real, poles.imag, marker="x", color="tab:red", s=90, label="полюса"
    )
    plt.axhline(0, color="0.8", lw=0.8)
    plt.axvline(0, color="0.8", lw=0.8)
    plt.gca().set_aspect("equal")
    plt.title("Нули и полюса фильтра")
    plt.xlabel("Re z")
    plt.ylabel("Im z")
    plt.legend(loc="lower left")
    _save_plot(path)


def plot_response(response: np.ndarray, path: Path) -> None:
    """Построить и сохранить АЧХ |H(z_k)| для k = 0..N/2.

    :param response: комплексные значения H(z_k), k = 0..N-1
    :param path: файл для сохранения графика
    """
    plt.figure(figsize=(10, 4))
    half = response[: response.size // 2 + 1]
    plt.plot(np.abs(half))
    plt.title("АЧХ фильтра |H(z_k)|")
    plt.xlabel("номер гармоники k")
    plt.ylabel("|H|")
    plt.grid(alpha=0.3)
    _save_plot(path)


def plot_filtering(series: np.ndarray, filtered: np.ndarray, path: Path) -> None:
    """Построить и сохранить исходный и отфильтрованный ряды.

    :param series: исходный ряд
    :param filtered: отфильтрованный ряд
    :param path: файл для сохранения графика
    """
    plt.figure(figsize=(10, 4))
    plt.plot(series, color="0.7", label="исходный traffic")
    plt.plot(filtered, color="tab:green", lw=1.2, label="после фильтра y")
    plt.title("Фильтрация аномальной частоты")
    plt.xlabel("временная точка")
    plt.ylabel("пакетов/с")
    plt.legend()
    _save_plot(path)
