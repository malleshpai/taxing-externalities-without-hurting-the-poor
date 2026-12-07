"""Calibration of the lognormal model of Section 5.1 to US air travel (Section 7 of the paper).

All notation follows the paper:

    rho      willingness to pay (WTP), log rho ~ N(mu_rho, s_rho^2), CDF H, density h
    theta_t  value for money,           log theta_t ~ N(-s_t^2/2, s_t^2)   (so E[theta_t] = 1)
    theta_v  value for the good,        theta_v = rho * theta_t
    q        corr(log rho, log theta_t)
    xi       corr(log theta_v, log theta_t)
    beta     Cov(log theta_v, log rho) / s_rho^2 = 1 + q s_t / s_rho          (eq. (11) in the paper)
    J(z)     virtual value, eq. (12):
             alpha E[theta_v] z^beta / E[rho^beta] + (1-alpha) (z - (H(z e^{(1-beta) s_rho^2}) - H(z)) / h(z))

Marginal utility is v'(x) = x^(-a), i.e. demand has constant price elasticity -1/a, and damages are linear.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.special import log_ndtr, ndtr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

SQRT2PI = math.sqrt(2.0 * math.pi)


# ----------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------
def _read_csv(name: str) -> list[dict]:
    with open(DATA / name, newline="") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def load_trips() -> np.ndarray:
    """Share of adults taking 0, 1, ..., 8, 9+ round trips in 2015."""
    return np.array([float(r["share"]) for r in _read_csv("trips_2015.csv")])


def load_travel_by_income() -> np.ndarray:
    """3x3 array, rows = (never, occasional, frequent), columns = income (0-40, 40-80, 80+), as shares."""
    rows = _read_csv("air_travel_by_income_2015.csv")
    return np.array([[float(r[k]) / 100.0 for r in rows] for k in ("never_flown", "occasional", "frequent")])


def load_income(column: str = "census_2021") -> tuple[list[str], np.ndarray]:
    rows = _read_csv("household_income.csv")
    return [r["bin"] for r in rows], np.array([float(r[column]) / 100.0 for r in rows])


INCOME_BIN_EDGES = np.array([15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0])  # thousand dollars
INCOME_BRACKETS = (40.0, 80.0)  # thousand dollars, YouGov brackets
# Continuous consumption is mapped to a number of trips by rounding: [0, .5) -> 0, [.5, 1.5) -> 1, ...
TRIP_EDGES = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5])


# ----------------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    """Inputs that are set from outside sources rather than estimated."""

    price: float = 459.0  # kappa: average round-trip fare (BTS), dollars
    elasticity: float = -1.146  # price elasticity of demand (Brons et al. 2002)
    pigou: float = 50.0  # Pigouvian tax E[theta_d / theta_t], dollars per round trip
    mu_income: float = 4.2  # log household income (thousand dollars): mean
    sd_income: float = 0.9  # ... and standard deviation
    # The planner is indifferent between taking `redistribution_ratio` dollars from a household with
    # income `rich` and giving one dollar to a household with income `poor` (welfare weights i^-gamma).
    redistribution_ratio: float = 2.0
    rich: float = 100.0
    poor: float = 10.0
    last_bin_weight: float = 10.0  # weight on the "9+ trips" bin when fitting the WTP distribution
    mean_trips_survey: float = 2.1  # average trips per adult reported by the survey (not targeted by default)

    @property
    def a(self) -> float:
        return -1.0 / self.elasticity

    @property
    def gamma(self) -> float:
        return math.log(self.redistribution_ratio) / math.log(self.rich / self.poor)

    @property
    def s_t(self) -> float:
        """Standard deviation of log theta_t."""
        return self.gamma * self.sd_income


@dataclass
class Calibration:
    settings: Settings
    mu_rho: float
    s_rho: float
    q: float  # corr(log rho, log theta_t)
    cut1: float  # WTP cutoffs that separate the three YouGov answers
    cut2: float
    fit_wtp: float = float("nan")
    fit_corr: float = float("nan")
    # derived
    s_t: float = field(init=False)
    s_v: float = field(init=False)
    mu_v: float = field(init=False)
    xi: float = field(init=False)
    beta: float = field(init=False)
    mean_theta_v: float = field(init=False)
    mean_rho_beta: float = field(init=False)
    mean_theta_d: float = field(init=False)

    def __post_init__(self):
        s = self.settings
        self.s_t = s.s_t
        # log theta_v = log rho + log theta_t
        self.s_v = math.sqrt(self.s_rho**2 + self.s_t**2 + 2 * self.q * self.s_rho * self.s_t)
        self.xi = (self.q * self.s_rho + self.s_t) / self.s_v
        self.beta = 1.0 + self.q * self.s_t / self.s_rho
        self.mu_v = self.mu_rho - self.s_t**2 / 2
        self.mean_theta_v = math.exp(self.mu_v + self.s_v**2 / 2)
        self.mean_rho_beta = math.exp(self.beta * self.mu_rho + self.beta**2 * self.s_rho**2 / 2)
        # Pigouvian tax = E[theta_d / theta_t] = E[theta_d] E[1/theta_t] and E[1/theta_t] = exp(s_t^2)
        self.mean_theta_d = s.pigou * math.exp(-self.s_t**2)

    def summary(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "settings"}
        d["gamma"] = self.settings.gamma
        return d


# ----------------------------------------------------------------------------------------------------
# Step 1: distribution of WTP from the distribution of trips
# ----------------------------------------------------------------------------------------------------
def trip_shares(mu_rho: float, s_rho: float, total_price: float, a: float) -> np.ndarray:
    """Share of the population with 0, 1, ..., 8, 9+ trips when everybody faces `total_price` per trip.

    Consumption is x = (rho / price)^(1/a), so x <= e  <=>  rho <= price * e^a.
    """
    cuts = (np.log(total_price) + a * np.log(TRIP_EDGES) - mu_rho) / s_rho
    cdf = np.concatenate(([0.0], ndtr(cuts), [1.0]))
    return np.diff(cdf)


def fit_wtp(trips: np.ndarray, s: Settings, method: str = "wls") -> tuple[float, float, float]:
    """Fit (mu_rho, s_rho).

    'wls'       weighted least squares on the ten trip bins (the criterion used in the paper)
    'ml'        multinomial maximum likelihood on the ten trip bins
    'wls+mean'  'wls' plus the relative deviation of the model's mean number of trips from the survey mean
    """
    w = np.ones_like(trips)
    w[-1] = s.last_bin_weight

    def loss(p):
        mu, log_s = p
        m = trip_shares(mu, math.exp(log_s), s.price, s.a)
        if method == "ml":
            return float(-np.sum(trips * np.log(np.maximum(m, 1e-300))))
        dev = w * (m - trips)
        if method == "wls+mean":
            sig = math.exp(log_s)
            mean = math.exp((mu - math.log(s.price)) / s.a + sig**2 / (2 * s.a**2))
            dev = np.append(dev, mean / s.mean_trips_survey - 1.0)
        return float(np.linalg.norm(dev))

    best = None
    for start in [(5.0, 0.5), (4.0, 0.0), (6.0, 1.0), (0.8, 0.0)]:
        r = optimize.minimize(loss, start, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], math.exp(best.x[1]), best.fun


# ----------------------------------------------------------------------------------------------------
# Step 2: correlation of WTP and value for money from air travel by income
# ----------------------------------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


def _cond_cdf(y_cut: float, q: float, e_lo: float, e_hi: float) -> float:
    """P(Y <= y_cut | E in (e_lo, e_hi)) for standard normals (Y, E) with correlation q."""
    lo, hi = max(e_lo, -9.0), min(e_hi, 9.0)
    e = 0.5 * (hi - lo) * _GL_X + 0.5 * (hi + lo)
    wts = 0.5 * (hi - lo) * _GL_W
    pdf = np.exp(-0.5 * e**2) / SQRT2PI
    num = np.sum(wts * ndtr((y_cut - q * e) / math.sqrt(1 - q**2)) * pdf)
    return float(num / (ndtr(hi) - ndtr(lo)))


def income_brackets_in_e(s: Settings) -> list[tuple[float, float]]:
    """The income brackets 0-40, 40-80, 80+ in terms of E = standardized log theta_t (high E = poor)."""

    def e_of(income: float) -> float:
        return (s.mu_income - math.log(income)) / s.sd_income

    b1, b2 = INCOME_BRACKETS
    return [(e_of(b1), math.inf), (e_of(b2), e_of(b1)), (-math.inf, e_of(b2))]


def travel_by_income(mu_rho, s_rho, q, cut1, cut2, s: Settings) -> np.ndarray:
    """Model counterpart of `load_travel_by_income()`."""
    y1, y2 = (math.log(cut1) - mu_rho) / s_rho, (math.log(cut2) - mu_rho) / s_rho
    out = np.empty((3, 3))
    for j, (lo, hi) in enumerate(income_brackets_in_e(s)):
        p1, p2 = _cond_cdf(y1, q, lo, hi), _cond_cdf(y2, q, lo, hi)
        out[:, j] = (p1, p2 - p1, 1 - p2)
    return out


def fit_correlation(obs: np.ndarray, mu_rho, s_rho, s: Settings):
    def loss(p):
        q = math.tanh(p[0])
        m = travel_by_income(mu_rho, s_rho, q, math.exp(p[1]), math.exp(p[1]) + math.exp(p[2]), s)
        return float(np.linalg.norm(m - obs))

    best = None
    for start in [(-0.1, math.log(20), math.log(3000)), (-0.6, math.log(35), math.log(1200)), (-0.3, 3.0, 6.0)]:
        r = optimize.minimize(loss, start, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=40000))
        if best is None or r.fun < best.fun:
            best = r
    q = math.tanh(best.x[0])
    c1 = math.exp(best.x[1])
    return q, c1, c1 + math.exp(best.x[2]), best.fun


def calibrate(s: Settings | None = None, method: str = "wls") -> Calibration:
    s = s or Settings()
    mu_rho, s_rho, f1 = fit_wtp(load_trips(), s, method)
    q, c1, c2, f2 = fit_correlation(load_travel_by_income(), mu_rho, s_rho, s)
    return Calibration(s, mu_rho, s_rho, q, c1, c2, fit_wtp=f1, fit_corr=f2)


# ----------------------------------------------------------------------------------------------------
# Step 3: optimal taxes
# ----------------------------------------------------------------------------------------------------
def virtual_value(y: np.ndarray, cal: Calibration, alpha: float) -> np.ndarray:
    """J at rho = exp(mu_rho + s_rho * y)."""
    rho = np.exp(cal.mu_rho + cal.s_rho * y)
    j_alloc = cal.mean_theta_v * rho**cal.beta / cal.mean_rho_beta
    # (H(z e^k) - H(z)) / h(z) = z s_rho (Phi(y + d) - Phi(y)) / phi(y),  d = k / s_rho = (1 - beta) s_rho
    d = (1 - cal.beta) * cal.s_rho
    log_phi = -0.5 * y**2 - math.log(SQRT2PI)
    neg = y < 0  # use the lower tail for y < 0 and the upper tail otherwise, for accuracy
    ratio = np.where(
        neg,
        np.exp(log_ndtr(y + d) - log_phi) - np.exp(log_ndtr(y) - log_phi),
        np.exp(log_ndtr(-y) - log_phi) - np.exp(log_ndtr(-(y + d)) - log_phi),
    )
    j_util = rho * (1 - cal.s_rho * ratio)
    return alpha * j_alloc + (1 - alpha) * j_util


@dataclass
class Outcome:
    name: str
    mean_trips: float
    rebate: float
    trip_taxes: np.ndarray  # tax on the 1st, 2nd, ... round trip
    trip_dist: np.ndarray  # share with 0, 1, ..., 8, 9+ trips
    rebate_check: float = float("nan")  # rebate from the revenue formula (should equal `rebate`)


class Grid:
    """Grid in y = standardized log WTP, with trapezoid weights for expectations."""

    def __init__(self, cal: Calibration, y_max: float = 14.0, n: int = 400001):
        self.y = np.linspace(-y_max, y_max, n)
        dy = self.y[1] - self.y[0]
        self.w = np.exp(-0.5 * self.y**2) / SQRT2PI * dy
        self.w[[0, -1]] *= 0.5
        self.rho = np.exp(cal.mu_rho + cal.s_rho * self.y)

    def mean(self, f: np.ndarray) -> float:
        return float(np.sum(f * self.w))


def _trip_dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    cuts = np.interp(TRIP_EDGES, x, y)  # x is non-decreasing in y
    return np.diff(np.concatenate(([0.0], ndtr(cuts), [1.0])))


def linear_tax_outcome(cal: Calibration, g: Grid, tax: float, name: str, n_trips: int = 20) -> Outcome:
    s = cal.settings
    x = (g.rho / (s.price + tax)) ** (1 / s.a)
    xbar = g.mean(x)
    return Outcome(name, xbar, tax * xbar, np.full(n_trips, tax), _trip_dist(x, g.y), tax * xbar)


def optimal_linear_comparison(cal: Calibration, g: Grid, alpha: float) -> dict[str, float]:
    """Best linear tax (with equal redistribution) and share of welfare gain over Pigouvian taxation.

    Requires a < 1 (elasticity < -1) so that v(x) = x^(1-a)/(1-a) is finite at x = 0.
    """
    s = cal.settings
    a, cost = s.a, s.price + cal.mean_theta_d
    J = virtual_value(g.y, cal, alpha)
    pos = J > 0
    x_opt = np.zeros_like(J)
    x_opt[pos] = (J[pos] / cost) ** (1 / a)
    x_pig = (g.rho / (s.price + s.pigou)) ** (1 / a)

    # First-order condition for maximizing W(p) = E[J * (rho/p)^((1-a)/a)]/(1-a) - cost * E[(rho/p)^(1/a)]
    p_lin = cost * g.mean(g.rho ** (1 / a)) / g.mean(J * g.rho ** ((1 - a) / a))
    tau_lin = p_lin - s.price
    x_lin = (g.rho / p_lin) ** (1 / a)

    def welfare(x: np.ndarray) -> float:
        v = np.zeros_like(x)
        m = x > 0
        v[m] = x[m] ** (1 - a) / (1 - a)
        return g.mean(J * v) - cost * g.mean(x)

    w_opt, w_lin, w_pig = welfare(x_opt), welfare(x_lin), welfare(x_pig)
    return dict(
        tax=tau_lin,
        mean_trips=g.mean(x_lin),
        rebate=tau_lin * g.mean(x_lin),
        gain_share=(w_lin - w_pig) / (w_opt - w_pig),
    )


def optimal_tax_outcome(cal: Calibration, g: Grid, alpha: float, name: str, n_trips: int = 20) -> Outcome:
    """Optimal mechanism for weight `alpha` on the allocative objective (Theorem 1, Proposition 3)."""
    s = cal.settings
    a, cost = s.a, s.price + cal.mean_theta_d
    J = virtual_value(g.y, cal, alpha)
    pos = J > 0  # J is positive and increasing above some threshold (Lemma 4), so no ironing is needed there
    x = np.zeros_like(J)
    x[pos] = (J[pos] / cost) ** (1 / a)
    xbar = g.mean(x)

    # Marginal tax (net of the production cost) at the consumption level of type rho: T'(x*(rho)).
    mt = np.zeros_like(J)
    mt[pos] = cost * g.rho[pos] / J[pos] - s.price
    # T(x*(rho)) = int_0^{x*(rho)} T'(q) dq
    i0 = int(np.argmax(pos))
    T = np.zeros_like(J)
    dx = np.diff(x[i0:])
    T[i0 + 1 :] = np.cumsum(0.5 * (mt[i0 + 1 :] + mt[i0:-1]) * dx)
    T[i0:] += mt[i0] * x[i0]

    rebate = g.mean(T)

    # Check: revenue formula. E[t] - t(0) = int (rho - (1-H)/h) v(x*) dH with v(x) = x^(1-a)/(1-a).
    v = np.zeros_like(x)
    v[pos] = x[pos] ** (1 - a) / (1 - a)
    log_phi = -0.5 * g.y**2 - math.log(SQRT2PI)
    inv_hazard = g.rho * cal.s_rho * np.exp(log_ndtr(-g.y) - log_phi)
    check = g.mean((g.rho - inv_hazard) * v) - s.price * xbar

    grid_n = np.arange(0, n_trips + 1, dtype=float)
    T_at_n = np.interp(grid_n, x[i0:], T[i0:])
    T_at_n[0] = 0.0
    return Outcome(name, xbar, rebate, np.diff(T_at_n), _trip_dist(x[i0:], g.y[i0:]), check)


def run(cal: Calibration, n_trips: int = 20) -> dict[str, Outcome]:
    g = Grid(cal)
    return {
        "allocative": optimal_tax_outcome(cal, g, 1.0, "Allocative", n_trips),
        "utilitarian": optimal_tax_outcome(cal, g, 0.0, "Utilitarian", n_trips),
        "pigouvian": linear_tax_outcome(cal, g, cal.settings.pigou, "Pigouvian", n_trips),
        "no_tax": linear_tax_outcome(cal, g, 0.0, "No tax", n_trips),
    }


def income_bin_shares(s: Settings) -> np.ndarray:
    z = (np.log(INCOME_BIN_EDGES) - s.mu_income) / s.sd_income
    return np.diff(np.concatenate(([0.0], ndtr(z), [1.0])))


def fit_income(column: str = "census_2015") -> tuple[float, float]:
    """Lognormal (mu, sd) of household income fitted to the Census bins by least squares."""
    _, obs = load_income(column)

    def loss(p):
        z = (np.log(INCOME_BIN_EDGES) - p[0]) / math.exp(p[1])
        return float(np.linalg.norm(np.diff(np.concatenate(([0.0], ndtr(z), [1.0]))) - obs))

    r = optimize.minimize(loss, (4.2, math.log(0.9)), method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14))
    return r.x[0], math.exp(r.x[1])
