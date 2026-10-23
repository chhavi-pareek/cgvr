"""The perceptual weight on the visual axes (alloc/perception.py, Sim/Perception.cs)."""
import numpy as np

from alloc.perception import (acuity, angle_deg, eye_projection, eye_weight, g_velocity, hold, m_eccentricity,
                              perceptual_salience, pixel_weights, px_per_degree, rays)

EX, EY = eye_projection(28.0, 16 / 9)          # a 24-inch 16:9 monitor at 60 cm
PPD = px_per_degree(1080, EY)


def test_reddy_pieces_join():
    assert np.isclose(g_velocity(0.825), 60.0, atol=0.01)
    assert np.isclose(g_velocity(118.3), 0.1, atol=0.01)
    assert np.isclose(m_eccentricity(5.79), 1.0, atol=1e-3)
    assert np.isclose(m_eccentricity(5.79 + 1e-9), 1.0, atol=1e-3)


def test_acuity_falls_with_velocity_and_eccentricity():
    v, e = np.linspace(0, 200, 401), np.linspace(0, 90, 181)
    assert (np.diff(g_velocity(v)) <= 1e-12).all()
    assert (np.diff(m_eccentricity(e)) <= 1e-12).all()
    assert acuity(0, 0) == 60.0


def test_geometry():
    assert np.isclose(px_per_degree(1000, 1.0), 500 * np.pi / 180)
    assert np.isclose(angle_deg(rays([0.0, 0.0], 1.0, 1.0), rays([1.0, 0.0], 1.0, 1.0)), 45.0)
    assert np.isclose(PPD, 37.8007, atol=1e-3)


def test_eye_weight_values():
    """The cross-check vector: ParitySmoke asserts the same numbers from Perception.cs."""
    w = eye_weight(np.array([0, 10, 20, 40, 10.0]), np.array([0, 0, 0, 0, 60.0]), PPD)
    assert np.allclose(w, [1.0, 1.0, 0.235469, 0.019795, 0.042189], atol=1e-5)


def test_salience_is_area_where_the_eye_rests():
    area = np.array([1.0, 0.5, 0.0, 1.0])
    ndc = np.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.5], [0.9, 0.0]])
    s = perceptual_salience(area, ndc, ndc, 1 / 60, EX, EY, 1080)
    assert np.allclose(s[:3], area[:3]) and 0 < s[3] < area[3]
    moving = perceptual_salience(area, ndc, ndc - [0.0, 0.3], 1 / 60, EX, EY, 1080)
    assert (moving <= s + 1e-12).all() and moving[0] < s[0]
    off = perceptual_salience(area, ndc, ndc, 1 / 60, EX, EY, 1080, gaze=(0.9, 0.0))
    assert off[3] == area[3] and off[0] < s[0]


def test_coarse_display_resolves_everything():
    """Below the eye's limit everywhere, the weight is 1: the display, not the eye, limits detail."""
    assert (pixel_weights(64, 36, EX, EY) == 1.0).all()
    w = pixel_weights(192, 108, *eye_projection(90.0, 16 / 9))
    assert w.max() == 1.0 and w[54, 96] == 1.0


def test_hold_moves_in_steps():
    h = hold(np.array([0.5, 0.5]), np.array([np.nan, 0.6]))
    assert np.allclose(h, [0.5, 0.6])
    assert np.allclose(hold(np.array([0.29, 1.21]), np.array([0.6, 0.6])), [0.29, 1.21])
    assert np.allclose(hold(np.array([0.31, 1.19]), np.array([0.6, 0.6])), [0.6, 0.6])
    assert np.allclose(hold(np.array([0.31, 1.19]), np.array([0.6, 0.6]), band=1.0), [0.31, 1.19])
