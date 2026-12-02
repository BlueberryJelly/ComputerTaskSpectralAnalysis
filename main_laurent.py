"""Ряды Лорана и фильтрация аномальной частоты в сетевом трафике."""

import argparse
import sys
from pathlib import Path

import numpy as np

from src.config import HARMONICS, K_MAX, POLE_RADIUS
from src.data_loader import load_traffic
from src.dft import spectrum
from src.filtering import apply_filter, sample_response
from src.filters import TransferFunction, notch_filter
from src.formatting import format_laurent, format_polynomial
from src.fourier import find_peaks, fourier_coefficients, trig_polynomial
from src.laurent import complex_coefficients, laurent_polynomial
from src.plotting import plot_filtering, plot_pole_zero, plot_response, plot_spectrum


def amplitudes_of(series: np.ndarray) -> np.ndarray:
    """Вычислить амплитуды A_k, k = 0..K_MAX."""
    return np.hypot(*fourier_coefficients(series, K_MAX))


def report_coefficients(series: np.ndarray) -> np.ndarray:
    """Вывести c_k, |c_k|, A_k и вернуть c_k для k = 0..K_MAX."""
    a, b = fourier_coefficients(series, K_MAX)
    c = complex_coefficients(a, b)
    amplitudes = np.hypot(a, b)
    print("k      Re c_k     Im c_k     |c_k|      A_k/2")
    for k in range(K_MAX + 1):
        print(
            f"{k:<4}{c[k].real:10.3f}{c[k].imag:11.3f}"
            f"{abs(c[k]):10.3f}{amplitudes[k] / 2:11.3f}"
        )
    print(
        "max | |c_k| - A_k/2 | (k>=1) =",
        f"{np.max(np.abs(np.abs(c[1:]) - amplitudes[1:] / 2)):.2e}",
    )
    return c


def report_laurent(series: np.ndarray, c: np.ndarray) -> None:
    """Вывести ряд Лорана с первыми гармониками и сверить с многочленом Фурье."""
    print(format_laurent(c, HARMONICS))
    a, b = fourier_coefficients(series, K_MAX)
    deviation = np.max(
        np.abs(
            laurent_polynomial(c, series.size, HARMONICS)
            - trig_polynomial(a, b, series.size, HARMONICS)
        )
    )
    print(f"Отличие от тригонометрического многочлена K={HARMONICS}: {deviation:.2e}")


def report_filter(h: TransferFunction, n: int, anomalies: list[int]) -> None:
    """Вывести H(z), нули, полюса и проверку устойчивости."""
    print(
        f"H(z) = ({format_polynomial(h.numerator)}) / ({format_polynomial(h.denominator)})"
    )
    print("Нули:  ", np.round(h.zeros, 4), "|z| =", np.round(np.abs(h.zeros), 4))
    print("Полюса:", np.round(h.poles, 4), "|p| =", np.round(np.abs(h.poles), 4))
    print("Устойчив (все |p| < 1):", h.is_stable())
    response = sample_response(h, n)
    print("k      |H(z_k)|")
    for k in [
        *range(0, 6),
        *anomalies,
        *range(anomalies[0] - 2, anomalies[0] + 3),
        K_MAX,
    ]:
        print(f"{k:<4}{abs(response[k]):10.4f}")


def run(csv_path: Path, out_dir: Path) -> None:
    """Выполнить задачу №2 и сохранить графики.

    :param csv_path: путь к CSV с временным рядом трафика
    :param out_dir: директория для графиков
    :raises FileNotFoundError: если csv_path не существует
    :raises ValueError: если данные некорректны или аномалий не найдено
    """
    series = load_traffic(csv_path)
    anomalies = find_peaks(amplitudes_of(series))
    print("Аномальные k:", anomalies)

    c = report_coefficients(series)
    report_laurent(series, c)

    h = notch_filter(anomalies, series.size, POLE_RADIUS)
    report_filter(h, series.size, anomalies)

    filtered = apply_filter(series, h)
    print("|Y_k| на аномальных k:", np.abs(spectrum(filtered)[anomalies]).round(6))
    print(
        "Размах ряда: исходный",
        np.ptp(series).round(1),
        "фильтрованный",
        np.ptp(filtered).round(1),
    )
    print(f"Новые найденные пики после фильтра: {find_peaks(amplitudes_of(filtered))}")

    plot_pole_zero(h.zeros, h.poles, out_dir / "fig4_pole_zero.png")
    plot_response(sample_response(h, series.size), out_dir / "fig5_response.png")
    plot_filtering(series, filtered, out_dir / "fig6_filtered.png")
    plot_spectrum(
        amplitudes_of(series),
        out_dir / "fig7a_spectrum_before.png",
        "Амплитудный спектр до фильтра",
    )
    plot_spectrum(
        amplitudes_of(filtered),
        out_dir / "fig7b_spectrum_after.png",
        "Амплитудный спектр после фильтра",
    )


def main() -> int:
    """Разобрать аргументы командной строки и запустить задачу №2.

    :return: 0 при успехе, 1 при ошибке ввода-вывода или некорректных данных
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="путь к statistics.csv")
    parser.add_argument("-o", "--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        run(args.csv, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
