"""Priors and reparameterization of the estimated parameters."""

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from kipe.options import (
    NormalStartOptions,
    ParametersOptions,
    StudyFileError,
    UniformStartOptions,
)
from kipe.parameters import EstimatedParameter, build_parameterization

AVAILABLE = ("a", "b", "c")  # the forward solver's parameters


def _build(data: dict):
    options = TypeAdapter(ParametersOptions).validate_python(data)
    return build_parameterization(options, AVAILABLE)


@pytest.mark.parametrize(
    ("reparameterization", "spread", "theta0"),
    [
        ("log", {"relative_stddev": 0.1}, 0.0),
        ("multiplicative", {"relative_stddev": 0.1}, 1.0),
        ("additive", {"stddev": 0.1}, 0.0),
    ],
)
def test_new_parameterization_anchored_at_prior_means(reparameterization, spread, theta0):
    """A new parameterization is anchored at the prior means: theta at the anchor maps to
    them."""
    parameterization = _build({
        "reparameterization": reparameterization,
        "priors": {"c": {"mean": 2.0, **spread}, "a": {"mean": 0.25, **spread}},
    })
    theta = parameterization.anchor_theta()

    np.testing.assert_allclose(theta, [theta0, theta0])
    assert parameterization.to_physical(theta) == pytest.approx({"c": 2.0, "a": 0.25})
    assert parameterization.names == ["c", "a"]  # order of the study file


@pytest.mark.parametrize(
    ("reparameterization", "spread", "theta", "phi"),
    [
        ("log", {"relative_stddev": 0.1}, np.log(2.0), 6.0),
        ("log", {"relative_stddev": 0.1}, -np.log(2.0), 1.5),
        ("multiplicative", {"relative_stddev": 0.1}, 0.5, 1.5),
        ("additive", {"stddev": 0.1}, -0.5, 2.5),
    ],
)
def test_to_physical(reparameterization, spread, theta, phi):
    parameterization = _build({
        "reparameterization": reparameterization,
        "priors": {"c": {"mean": 3.0, **spread}},
    })

    assert parameterization.to_physical(np.array([theta])) == pytest.approx({"c": phi})


@pytest.mark.parametrize("reparameterization", ["log", "multiplicative"])
def test_relative_stddev_is_first_order_equivalent(reparameterization):
    """A small relative stddev gives about the same physical 1σ range for both maps."""
    parameterization = _build({
        "reparameterization": reparameterization,
        "priors": {"c": {"mean": 3.0, "relative_stddev": 0.01}},
    })
    np.testing.assert_allclose(parameterization.one_sigma_range(), [(2.97, 3.03)], rtol=1e-4)


def test_one_sigma_range():
    parameterization = _build({
        "reparameterization": "log",
        "priors": {
            "c": {"mean": 3.0, "relative_stddev": np.log(2.0)},
            "a": {"reparameterization": "additive", "mean": 0.0, "stddev": 0.1},
        },
    })
    np.testing.assert_allclose(parameterization.one_sigma_range(), [(1.5, 6.0), (-0.1, 0.1)])


def test_reparameterization_per_parameter():
    """The section's reparameterization is the default; each parameter can override it."""
    parameterization = _build({
        "reparameterization": "log",
        "priors": {
            "c": {"mean": 3.0, "relative_stddev": 0.1},
            "a": {"reparameterization": "additive", "mean": 0.0, "stddev": 0.05},
        },
    })
    kinds = [parameter.reparameterization for parameter in parameterization.parameters]
    assert kinds == ["log", "additive"]
    np.testing.assert_allclose(parameterization.stddev_theta(), [0.1, 0.05])


@pytest.mark.parametrize(
    ("reparameterization", "spread"),
    [
        ("log", {"relative_stddev": 0.5}),
        ("multiplicative", {"relative_stddev": 0.5}),
        ("additive", {"stddev": 0.5}),
    ],
)
def test_to_theta_inverts_to_physical(reparameterization, spread):
    """to_theta maps physical values back to theta, also away from the anchors."""
    parameterization = _build({
        "reparameterization": reparameterization,
        "priors": {"c": {"mean": 3.0, **spread}, "a": {"mean": 0.2, **spread}},
    })
    theta = parameterization.anchor_theta() + np.array([0.5, -0.25])
    physical = parameterization.to_physical(theta)
    np.testing.assert_allclose(parameterization.to_theta(physical), theta, rtol=1e-14)


def test_to_theta_needs_the_sign_of_the_anchor_for_log():
    """phi = phi0 e^theta has the sign of phi0: other values have no theta."""
    parameter = EstimatedParameter("c", "log", 3.0, 0.1)
    with pytest.raises(ValueError):
        parameter.to_theta(-1.0)


def test_unknown_parameter_lists_available():
    with pytest.raises(StudyFileError, match=r"no parameter d\. Available: a, b, c"):
        _build({
            "reparameterization": "log",
            "priors": {"d": {"mean": 1.0, "relative_stddev": 1}},
        })


@pytest.mark.parametrize(
    ("reparameterization", "mean"),
    [("log", 0.0), ("multiplicative", 0.0)],
)
def test_inadmissible_mean(reparameterization, mean):
    with pytest.raises(StudyFileError, match=f"'{reparameterization}' needs a nonzero mean"):
        _build({
            "reparameterization": reparameterization,
            "priors": {"c": {"relative_stddev": 0.1, "mean": mean}},
        })


@pytest.mark.parametrize(
    "data",
    [
        {"priors": {"c": {"relative_stddev": 0.1}}},  # reparameterization has no default
        {"reparameterization": "none", "priors": {"c": {"relative_stddev": 0.1}}},
        {"reparameterization": "log", "priors": {}},  # nothing selected
        {"reparameterization": "log", "priors": {"c": {"relative_stddev": 0.0}}},
        {"reparameterization": "log", "priors": {"c": {"mean": 1.0}}},  # no stddev
        {"reparameterization": "log", "priors": {"c": {"stddev": 0.1}}},  # absolute for log
        {"reparameterization": "additive", "priors": {"c": {"relative_stddev": 0.1}}},
        {
            "reparameterization": "log",
            "priors": {"c": {"relative_stddev": 0.1, "stddev": 0.1}},  # both
        },
        {  # the former key
            "reparameterization": "log",
            "priors": {"c": {"initial": 1.0, "relative_stddev": 0.1}},
        },
    ],
)
def test_invalid_options(data):
    with pytest.raises(ValidationError):
        TypeAdapter(ParametersOptions).validate_python(data)


@pytest.mark.parametrize(
    ("reparameterization", "stddev_theta", "lower", "upper", "rtol"),
    [
        ("log", 0.1, 2.0 * 0.99, 2.0 * 1.01, 1e-4),  # to first order
        ("multiplicative", 0.1, 2.0 * 0.99, 2.0 * 1.01, 1e-14),
        ("additive", 0.5, 2.0 - 0.005, 2.0 + 0.005, 1e-14),  # 0.01 of the stddev
    ],
)
def test_theta_step(reparameterization, stddev_theta, lower, upper, rtol):
    """A step of 0.01: 1 % of the parameter (log, multiplicative), 0.01 stddev (additive)."""
    parameter = EstimatedParameter("x", reparameterization, 2.0, stddev_theta)
    step, theta = parameter.theta_step(0.01), parameter.anchor_theta()
    assert parameter.to_physical(theta - step) == pytest.approx(lower, rel=rtol)
    assert parameter.to_physical(theta + step) == pytest.approx(upper, rel=rtol)


@pytest.mark.parametrize("reparameterization", ["log", "multiplicative", "additive"])
def test_derivative(reparameterization):
    """dphi/dtheta, against central differences of to_physical."""
    parameter = EstimatedParameter("x", reparameterization, 2.0, 0.1)
    theta, h = parameter.anchor_theta() + 0.3, 1e-6
    difference = (parameter.to_physical(theta + h) - parameter.to_physical(theta - h)) / (2 * h)
    assert parameter.derivative(theta) == pytest.approx(difference, rel=1e-9)


@pytest.mark.parametrize(
    "kind,mean,theta",
    [("log", -3.0, 0.5), ("multiplicative", 3.0, 0.0), ("additive", 3.0, -3.0)],
)
def test_validate_physical_accepts_admissible_parameters(kind, mean, theta):
    """Allow signed log parameters and zero physical values for linear parameterizations."""
    spread = {"stddev": 0.1} if kind == "additive" else {"relative_stddev": 0.1}
    parameterization = _build({
        "reparameterization": kind,
        "priors": {"a": {"mean": mean, **spread}},
    })
    parameterization.validate_physical(np.array([theta]))


@pytest.mark.parametrize(
    "kind,theta,error",
    [
        ("log", -1000.0, ValueError),
        ("log", 1000.0, OverflowError),
        ("log", np.nan, ValueError),
        ("log", np.inf, ValueError),
        ("multiplicative", np.inf, ValueError),
        ("additive", np.nan, ValueError),
    ],
)
def test_validate_physical_rejects_unrepresentable_parameters(kind, theta, error):
    """Reject nonfinite physical values, log underflow and exponential overflow."""
    spread = {"stddev": 0.1} if kind == "additive" else {"relative_stddev": 0.1}
    parameterization = _build({
        "reparameterization": kind,
        "priors": {"a": {"mean": 3.0, **spread}},
    })
    with pytest.raises(error):
        parameterization.validate_physical(np.array([theta]))


@pytest.mark.parametrize(
    ("reparameterization", "half_width", "phi_range"),
    [
        ("log", np.log(1.4), (2.0 / 1.4, 2.0 * 1.4)),  # within a factor of 1.4
        ("multiplicative", 0.3, (1.4, 2.6)),  # within 30 % of the mean
    ],
)
def test_draw_uniform_start(reparameterization, half_width, phi_range):
    """A uniform start: within the relative half width around the anchor; the same for the
    same seed and realization."""
    parameterization = _build({
        "reparameterization": reparameterization,
        "priors": {"c": {"mean": 2.0, "relative_stddev": 0.1}},
    })
    options = UniformStartOptions(type="uniform", relative_half_width=half_width, seed=3)

    starts = np.array([parameterization.draw_start(options, r) for r in range(200)])
    phi = np.array([parameterization.to_physical(start)["c"] for start in starts])
    assert phi_range[0] <= phi.min() < phi.max() <= phi_range[1]
    # uniform: the draws fill the interval, not only its middle
    width = phi_range[1] - phi_range[0]
    assert phi.max() - phi.min() > 0.9 * width
    np.testing.assert_allclose(parameterization.start_range(options), [phi_range])

    np.testing.assert_array_equal(parameterization.draw_start(options, 7), starts[7])
    other = UniformStartOptions(type="uniform", relative_half_width=half_width, seed=4)
    assert parameterization.draw_start(other, 7) != pytest.approx(starts[7])


def test_draw_start_is_independent_per_parameter():
    """Each parameter gets its own draw, whatever its order of magnitude, with the seed and the
    realization as the synthesis noise: numpy.random.default_rng([seed, realization])."""
    parameterization = _build({
        "reparameterization": "log",
        "priors": {
            "a": {"mean": 1e7, "relative_stddev": 0.1},
            "b": {"mean": 1e-3, "relative_stddev": 0.1},
            "c": {"mean": 1.0, "relative_stddev": 0.1, "reparameterization": "multiplicative"},
        },
    })
    options = UniformStartOptions(type="uniform", relative_half_width=0.3, seed=5)

    start = parameterization.draw_start(options, 2)

    offsets = np.random.default_rng([5, 2]).uniform(-1.0, 1.0, 3) * 0.3
    anchors = np.array([0.0, 0.0, 1.0])  # multiplicative: at 1
    np.testing.assert_array_equal(start, offsets + anchors)
    assert len(set(offsets)) == 3


def test_draw_normal_start():
    """A normal start: in theta around the anchors, with the relative stddev; with the priors'
    relative stddev, a draw from the prior."""
    parameterization = _build({
        "reparameterization": "log",
        "priors": {
            "a": {"mean": 1.0, "relative_stddev": 0.1},
            "b": {"mean": 5.0, "relative_stddev": 0.1, "reparameterization": "multiplicative"},
        },
    })
    options = NormalStartOptions(type="normal", relative_stddev=0.1, seed=0)

    starts = np.array([parameterization.draw_start(options, r) for r in range(4000)])

    np.testing.assert_allclose(starts.mean(axis=0), [0.0, 1.0], atol=0.01)
    np.testing.assert_allclose(starts.std(axis=0), [0.1, 0.1], rtol=0.05)
    expected = np.random.default_rng([0, 3]).normal(0.0, 1.0, 2) * 0.1 + [0.0, 1.0]
    np.testing.assert_array_equal(starts[3], expected)


def test_random_start_not_yet_for_additive_parameters():
    """An absolute width would have to be given per parameter: not supported yet."""
    parameterization = _build({
        "reparameterization": "log",
        "priors": {
            "a": {"mean": 1.0, "relative_stddev": 0.1},
            "b": {"mean": 0.0, "stddev": 0.5, "reparameterization": "additive"},
        },
    })
    options = UniformStartOptions(type="uniform", relative_half_width=0.3)

    with pytest.raises(StudyFileError, match=r"not yet additive ones \(b\)"):
        parameterization.draw_start(options, 0)
    with pytest.raises(StudyFileError, match="not yet additive"):
        parameterization.start_range(options)
