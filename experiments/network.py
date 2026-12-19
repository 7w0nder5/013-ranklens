"""Pairwise neural ranking with full-batch Adam. No serialized Python objects."""

import numpy as np


def objective(params, good, other):
    """Mean softplus(score(other) - score(good)) and its analytic gradients."""
    weights, bias, output = params
    left = np.tanh(good @ weights + bias)
    right = np.tanh(other @ weights + bias)
    diff = right - left
    logits = diff @ output
    loss = np.logaddexp(0, logits).mean()
    slope = np.exp(-np.logaddexp(0, -logits)) / len(logits)
    back = np.outer(slope, output)
    a = -back * (1 - left**2)
    b = back * (1 - right**2)
    return loss, (good.T @ a + other.T @ b, (a + b).sum(axis=0), diff.T @ slope)


def fit(good, other):
    if good.shape != other.shape or good.ndim != 2 or len(good) == 0:
        raise ValueError("expected aligned non-empty pair matrices")
    width = 16
    rng = np.random.default_rng(13)
    dims = good.shape[1]
    params = [
        rng.normal(0, dims**-0.5, (dims, width)),
        np.zeros(width),
        rng.normal(0, width**-0.5, width),
    ]
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    trace = []
    for step in range(1, 121):
        loss, gradients = objective(params, good, other)
        if not np.isfinite(loss):
            raise ArithmeticError("non-finite pairwise loss")
        if step == 1 or (step - 1) % 20 == 0:
            trace.append(float(loss))
        for i, grad in enumerate(gradients):
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad**2
            params[i] -= (
                0.015 * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
            )
    trace.append(float(objective(params, good, other)[0]))
    return params, trace


def predict(params, features):
    weights, bias, output = params
    return np.tanh(features @ weights + bias) @ output
