"""Jurik Moving Average (JMA) – port MQL4 implementace kompilovaný přes numba.

Výpočet odpovídá původnímu ``ta2.jma`` (čistý Python, desítky sekund na 100 tisíc svíček),
jen iteruje dopředu v čase místo MQL4 indexování od konce. Shodu hlídá test
``tests/test_jma.py`` proti referenční kopii původního kódu.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

WARMUP = 30


@njit(cache=True, error_model="numpy")
def _jma_kernel(series_in: np.ndarray, length: float, phase: float) -> np.ndarray:  # noqa: C901
    n = series_in.shape[0]
    out = np.zeros(n)
    fC0 = np.zeros(n)
    fA8 = np.zeros(n)
    fC8 = np.zeros(n)

    lst = np.zeros(128)
    ring1 = np.zeros(128)
    ring2 = np.zeros(11)
    buffer = np.zeros(62)

    limit_value = 63
    start_value = 64
    for i in range(limit_value + 1):
        lst[i] = -1000000.0
    for i in range(start_value, 128):
        lst[i] = 1000000.0

    init_flag = True
    if length < 1.0000000002:
        length_param = 0.0000000001
    else:
        length_param = (length - 1.0) / 2.0

    if phase < -100.0:
        phase_param = 0.5
    elif phase > 100.0:
        phase_param = 2.5
    else:
        phase_param = phase / 100.0 + 1.5

    log_param = math.log(math.sqrt(length_param)) / math.log(2.0)
    if log_param + 2.0 < 0.0:
        log_param = 0.0
    else:
        log_param = log_param + 2.0

    sqrt_param = math.sqrt(length_param) * log_param
    length_param = length_param * 0.9
    length_divider = length_param / (length_param + 2.0)

    loop_param = 0
    loop_criteria = 0
    cycle_limit = 0
    high_limit = 0
    counter_a = 0
    counter_b = 0
    cycle_delta = 0.0
    low_d_value = 0.0
    high_d_value = 0.0
    abs_value = 0.0
    param_a = 0.0
    param_b = 0.0
    jma_value = 0.0
    s_value = 0.0
    d_value = 0.0
    jma_temp = 0.0
    s58 = 0
    s60 = 0
    s40 = 0
    s38 = 0
    s68 = 0

    for t in range(n):
        series = series_in[t]
        if loop_param < 61:
            loop_param += 1
            buffer[loop_param] = series
        if loop_param > 30:
            if init_flag:
                init_flag = False
                diff_flag = 0
                for i in range(1, 30):
                    if buffer[i + 1] != buffer[i]:
                        diff_flag = 1
                high_limit = diff_flag * 30
                if high_limit == 0:
                    param_b = series
                else:
                    param_b = buffer[1]
                param_a = param_b
                if high_limit > 29:
                    high_limit = 29
            else:
                high_limit = 0

            for i in range(high_limit, -1, -1):
                if i == 0:
                    s_value = series
                else:
                    s_value = buffer[31 - i]

                if abs(s_value - param_a) > abs(s_value - param_b):
                    abs_value = abs(s_value - param_a)
                else:
                    abs_value = abs(s_value - param_b)
                d_value = abs_value + 0.0000000001

                if counter_a <= 1:
                    counter_a = 127
                else:
                    counter_a -= 1
                if counter_b <= 1:
                    counter_b = 10
                else:
                    counter_b -= 1

                if cycle_limit < 128:
                    cycle_limit += 1
                cycle_delta += d_value - ring2[counter_b]
                ring2[counter_b] = d_value
                if cycle_limit > 10:
                    high_d_value = cycle_delta / 10.0
                else:
                    high_d_value = cycle_delta / cycle_limit

                if cycle_limit > 127:
                    d_value = ring1[counter_a]
                    ring1[counter_a] = high_d_value
                    s68 = 64
                    s58 = s68
                    while s68 > 1:
                        if lst[s58] < d_value:
                            s68 = s68 // 2
                            s58 += s68
                        elif lst[s58] <= d_value:
                            s68 = 1
                        else:
                            s68 = s68 // 2
                            s58 -= s68
                else:
                    ring1[counter_a] = high_d_value
                    if (limit_value + start_value) > 127:
                        start_value -= 1
                        s58 = start_value
                    else:
                        limit_value += 1
                        s58 = limit_value
                    if limit_value > 96:
                        s38 = 96
                    else:
                        s38 = limit_value
                    if start_value < 32:
                        s40 = 32
                    else:
                        s40 = start_value

                s68 = 64
                s60 = s68
                while s68 > 1:
                    if lst[s60] >= high_d_value:
                        if lst[s60 - 1] <= high_d_value:
                            s68 = 1
                        else:
                            s68 = s68 // 2
                            s60 -= s68
                    else:
                        s68 = s68 // 2
                        s60 += s68
                    if s60 == 127 and high_d_value > lst[127]:
                        s60 = 128

                if cycle_limit > 127:
                    if s58 >= s60:
                        if ((s38 + 1) > s60) and ((s40 - 1) < s60):
                            low_d_value += high_d_value
                        elif (s40 > s60) and ((s40 - 1) < s58):
                            low_d_value += lst[s40 - 1]
                    elif s40 >= s60:
                        if ((s38 + 1) < s60) and ((s38 + 1) > s58):
                            low_d_value += lst[s38 + 1]
                    elif (s38 + 2) > s60:
                        low_d_value += high_d_value
                    elif ((s38 + 1) < s60) and ((s38 + 1) > s58):
                        low_d_value += lst[s38 + 1]

                    if s58 > s60:
                        if ((s40 - 1) < s58) and ((s38 + 1) > s58):
                            low_d_value -= lst[s58]
                        elif (s38 < s58) and ((s38 + 1) > s60):
                            low_d_value -= lst[s38]
                    else:
                        if ((s38 + 1) > s58) and ((s40 - 1) < s58):
                            low_d_value -= lst[s58]
                        elif (s40 > s58) and (s40 < s60):
                            low_d_value -= lst[s40]

                if s58 <= s60:
                    if s58 >= s60:
                        lst[s60] = high_d_value
                    else:
                        for j in range(s58 + 1, s60):
                            lst[j - 1] = lst[j]
                        lst[s60 - 1] = high_d_value
                else:
                    for j in range(s58 - 1, s60 - 1, -1):
                        lst[j + 1] = lst[j]
                    lst[s60] = high_d_value

                if cycle_limit <= 127:
                    low_d_value = 0.0
                    for j in range(s40, s38 + 1):
                        low_d_value += lst[j]

                if (loop_criteria + 1) > 31:
                    loop_criteria = 31
                else:
                    loop_criteria += 1

                jma_temp = 0.0
                sqrt_divider = sqrt_param / (sqrt_param + 1.0)

                if loop_criteria <= 30:
                    if s_value - param_a > 0:
                        param_a = s_value
                    else:
                        param_a = s_value - (s_value - param_a) * sqrt_divider
                    if s_value - param_b < 0:
                        param_b = s_value
                    else:
                        param_b = s_value - (s_value - param_b) * sqrt_divider

                    jma_temp = series

                    if loop_criteria == 30:
                        fC0[t] = series
                        if math.ceil(sqrt_param) >= 1:
                            int_part = math.ceil(sqrt_param)
                        else:
                            int_part = 1.0
                        left_int = float(math.trunc(int_part))
                        if math.floor(sqrt_param) >= 1:
                            int_part = math.floor(sqrt_param)
                        else:
                            int_part = 1.0
                        right_part = float(math.trunc(int_part))

                        if left_int == right_part:
                            d_value = 1.0
                        else:
                            d_value = (sqrt_param - right_part) / (left_int - right_part)

                        up_shift = int(right_part) if right_part <= 29 else 29
                        dn_shift = int(left_int) if left_int <= 29 else 29
                        fA8[t] = (series - buffer[loop_param - up_shift]) * (1 - d_value) / right_part + (
                            series - buffer[loop_param - dn_shift]
                        ) * d_value / left_int
                else:
                    d_value = low_d_value / (s38 - s40 + 1)
                    if 0.5 <= log_param - 2.0:
                        power_value = log_param - 2.0
                    else:
                        power_value = 0.5

                    ratio_pow = math.pow(abs_value / d_value, power_value)
                    if log_param >= ratio_pow:
                        d_value = ratio_pow
                    else:
                        d_value = log_param
                    if d_value < 1:
                        d_value = 1.0

                    power_value = math.pow(sqrt_divider, math.sqrt(d_value))
                    if s_value - param_a > 0:
                        param_a = s_value
                    else:
                        param_a = s_value - (s_value - param_a) * power_value
                    if s_value - param_b < 0:
                        param_b = s_value
                    else:
                        param_b = s_value - (s_value - param_b) * power_value

            if loop_criteria > 30:
                jma_temp = out[t - 1]
                power_value = math.pow(length_divider, d_value)
                square_value = power_value * power_value
                fC0[t] = (1 - power_value) * series + power_value * fC0[t - 1]
                fC8[t] = (series - fC0[t]) * (1 - length_divider) + length_divider * fC8[t - 1]
                fA8[t] = (phase_param * fC8[t] + fC0[t] - jma_temp) * (
                    power_value * (-2.0) + square_value + 1
                ) + square_value * fA8[t - 1]
                jma_temp += fA8[t]

            jma_value = jma_temp

        if loop_param <= 30:
            jma_value = 0.0
        out[t] = jma_value

    for t in range(min(WARMUP, n)):
        out[t] = np.nan
    return out


def jma(values: np.ndarray, period: float, phase: float = 0.0) -> np.ndarray:
    """JMA řady ``values``. Prvních ``WARMUP`` (30) hodnot je NaN.

    ``period`` – délka vyhlazení (5, 50, 500 …), ``phase`` – −100 (zpožděnější, hladší)
    až +100 (rychlejší, víc překmitává).
    """
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if np.isnan(arr).any():
        raise ValueError("JMA nepodporuje NaN ve vstupu.")
    return _jma_kernel(arr, float(period), float(phase))
