"""Текстовое представление формул для вывода в консоль и отчёт."""

import numpy as np
from .config import DIGITS


def format_number(value: float, digits: int = DIGITS) -> str:
    """Округлить число и убрать незначащие нули: 1.860 -> 1.86, 1.000 -> 1, -0.0001 -> 0."""
    text = f"{round(value, digits) + 0.0:.{digits}f}"
    return text.rstrip("0").rstrip(".")


def format_complex(value: complex) -> str:
    """Записать комплексное число как (re ± im i) без незначащих нулей."""
    sign = "-" if value.imag < 0 else "+"
    return f"({format_number(value.real)} {sign} {format_number(abs(value.imag))}i)"


def format_laurent(c: np.ndarray, order: int) -> str:
    """Записать ряд Лорана с гармониками 1..order."""
    terms = [format_number(c[0].real, 2)]
    for k in range(1, order + 1):
        terms.append(f"{format_complex(c[k])}z^{k}")
        terms.append(f"{format_complex(c[k].conjugate())}z^-{k}")
    return "T(t) ≈ " + " + ".join(terms)


def _term(magnitude: str, power: int, var: str) -> str:
    """Записать одночлен: коэффициент 1 опускается, степень 1 не пишется."""
    if power == 0:
        return magnitude
    head = "" if magnitude == "1" else magnitude
    return f"{head}{var}" + (f"^{power}" if power > 1 else "")


def format_polynomial(coefficients: np.ndarray, var: str = "z") -> str:
    """Записать многочлен по убыванию степеней, например z^2 - 1.86z + 1.

    Члены с нулевым (после округления) коэффициентом пропускаются.
    """
    degree = coefficients.size - 1
    terms = []
    for i, coef in enumerate(np.real(coefficients)):
        magnitude = format_number(abs(coef))
        if magnitude != "0":
            terms.append(("-" if coef < 0 else "+", _term(magnitude, degree - i, var)))
    if not terms:
        return "0"
    first_sign, first_body = terms[0]
    text = ("-" if first_sign == "-" else "") + first_body
    return text + "".join(f" {s} {b}" for s, b in terms[1:])
