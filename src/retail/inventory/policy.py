"""Inventory maths (pure functions, unit-tested).

Notation (per store-SKU, demand per OPEN day):
    mu_d, sigma_d : forecast daily demand and its uncertainty
    L, sigma_L    : supplier lead time mean / std (days)
    R             : review period (days)
    z             : service-level factor, e.g. 1.645 for 95% cycle service level
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

OPEN_FRACTION = 6 / 7          # the business trades 6 days a week


def z_value(service_level: float) -> float:
    return float(norm.ppf(service_level))


def safety_stock(z, mu_d, sigma_d, lead_mean, lead_std):
    """SS = z * sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)  (demand AND lead-time uncertainty).

    Lead times are in calendar days; demand happens on open days only, so the
    effective number of demand days is L * OPEN_FRACTION.
    """
    Ld = np.asarray(lead_mean) * OPEN_FRACTION
    sLd = np.asarray(lead_std) * OPEN_FRACTION
    return z * np.sqrt(Ld * np.asarray(sigma_d) ** 2 + np.asarray(mu_d) ** 2 * sLd ** 2)


def reorder_point(mu_d, lead_mean, ss):
    return np.asarray(mu_d) * np.asarray(lead_mean) * OPEN_FRACTION + ss


def order_up_to(mu_d, lead_mean, review, ss):
    return np.asarray(mu_d) * (np.asarray(lead_mean) + review) * OPEN_FRACTION + ss


def normal_loss(z):
    """Standard normal loss function L(z) = phi(z) - z * (1 - Phi(z)) = E[max(Z - z, 0)]."""
    z = np.asarray(z, float)
    return norm.pdf(z) - z * (1 - norm.cdf(z))


def stockout_probability(on_hand, mu_h, sigma_h):
    """P(demand over horizon > stock on hand), Normal approximation, no replenishment arriving."""
    sigma_h = np.maximum(np.asarray(sigma_h, float), 1e-6)
    return 1 - norm.cdf((np.asarray(on_hand, float) - np.asarray(mu_h, float)) / sigma_h)


def expected_shortage(on_hand, mu_h, sigma_h):
    """Expected units short over the horizon = sigma * L((on_hand - mu) / sigma)."""
    sigma_h = np.maximum(np.asarray(sigma_h, float), 1e-6)
    return sigma_h * normal_loss((np.asarray(on_hand, float) - np.asarray(mu_h, float)) / sigma_h)


def eoq(annual_demand, order_cost, unit_cost, holding_rate):
    """Economic order quantity sqrt(2DK / h)."""
    h = np.maximum(np.asarray(unit_cost) * holding_rate, 1e-6)
    return np.sqrt(2 * np.maximum(np.asarray(annual_demand), 0) * order_cost / h)


def days_of_supply(on_hand, mu_d):
    """Calendar days the current stock lasts at the forecast rate."""
    mu_d = np.asarray(mu_d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.asarray(on_hand, float) / (mu_d * OPEN_FRACTION)
    return np.where(mu_d > 0, d, np.inf)


def ceil_int(x):
    return np.ceil(np.maximum(np.asarray(x, float), 0)).astype(int)


def risk_band(p):
    p = np.asarray(p)
    return np.where(p >= 0.5, "High", np.where(p >= 0.2, "Medium", "Low"))


def round_up(x: float) -> int:
    return int(math.ceil(max(x, 0)))
