"""Global quadratic least-squares mass calibration on a normalized domain.

Store the small correction, f(x)-x, instead of fitting the large identity term.
For u=(x-center)/scale, f(x)=x+c0+c1*u+c2*u**2. This is a quadratic
in observed m/z, with unweighted residuals measured in reference m/z units.
"""
import numpy as np
from .lockmass_pairs import lock_pairs


def validate_polynomial_operation(operation):
    """Validate stored coefficients and anchors without silently filtering them."""
    if operation.get('polynomial_degree') != 2:
        raise ValueError('Polynomial lock-mass calibration supports degree 2 only')
    if operation.get('extrapolation') != 'polynomial':
        raise ValueError('Polynomial calibration must use polynomial extrapolation')
    lock_pairs(operation.get('observed_masses'), operation.get('target_masses'))
    try:
        coefficients = np.asarray(operation.get('polynomial_coefficients'), dtype=np.float64)
        center = float(operation['normalization_center'])
        scale = float(operation['normalization_scale'])
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError('Invalid polynomial coefficients or normalization') from error
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
        raise ValueError('Polynomial calibration needs three finite coefficients')
    if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Polynomial normalization needs a finite center and positive scale')
    return coefficients, center, scale


def polynomial_axis_deviation(mass, operation):
    """Check the analytic derivative over the entire requested interval.

    The derivative of a quadratic is linear, so its extrema are at the interval
    endpoints. This detects folding between bins as well as at sampled bins.
    Return the maximum absolute scale change, for the GUI's existing fit gate.
    """
    coefficients, center, scale = validate_polynomial_operation(operation)
    values = np.asarray(mass, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError('Polynomial calibration needs finite mass coordinates')
    with np.errstate(over='ignore', invalid='ignore'):
        ends = (np.array([values.min(), values.max()]) - center) / scale
        derivatives = 1.0 + (coefficients[1] + 2.0 * coefficients[2] * ends) / scale
    if not np.isfinite(derivatives).all() or np.any(derivatives <= 0):
        raise ValueError('Polynomial calibration must have positive slope across the full mass range')
    return float(np.max(np.abs(derivatives - 1.0)))


def evaluate_polynomial_curve(mass, operation):
    coefficients, center, scale = validate_polynomial_operation(operation)
    polynomial_axis_deviation(mass, operation)
    values = np.asarray(mass, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        result = values + np.polynomial.polynomial.polyval((values - center) / scale, coefficients)
    if not np.isfinite(result).all():
        raise ValueError('Polynomial calibration produced non-finite masses')
    return result


def fit_polynomial_curve(observed, target):
    """Fit all accepted locks equally; at least three distinct pairs are needed."""
    x, y = lock_pairs(observed, target)
    center = float(x[0] + (x[-1] - x[0]) / 2.0)
    scale = float((x[-1] - x[0]) / 2.0)
    if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Observed lock masses have an invalid polynomial domain')
    u = (x - center) / scale
    design = np.column_stack([np.ones_like(u), u, u * u])
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(design, y - x, rcond=None)
    except np.linalg.LinAlgError as error:
        raise ValueError('Could not solve the quadratic lock-mass fit') from error
    if rank != 3:
        raise ValueError('Lock masses do not determine a full-rank quadratic fit')
    operation = dict(type='lock_mass', calibration_model='polynomial', polynomial_degree=2,
                     polynomial_coefficients=coefficients.tolist(),
                     normalization_center=center, normalization_scale=scale,
                     observed_masses=x.tolist(), target_masses=y.tolist(),
                     extrapolation='polynomial', fit_method='quadratic_least_squares')
    evaluate_polynomial_curve(x, operation)
    return operation
