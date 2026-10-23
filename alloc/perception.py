"""What a viewer can resolve: a perceptual weight on the visual axes.

The view salience (alloc/factored.view_salience, the engine's coverage pass) counts the pixels an
agent covers, as if every pixel were seen alike. The eye resolves fine detail only near where it
looks, and less of it on an image moving across the retina. Reddy's model of the highest visible
spatial frequency (IEEE CG&A 21(5), 2001; Kelly's spatiotemporal contrast sensitivity for the
velocity term, Rovamo and Virsu's cortical magnification for the eccentricity term), in cycles per
degree, at retinal velocity v (deg/s) and eccentricity e (deg):

    H(v, e) = G(v) * M(e)
    G(v) = 60                       v <= 0.825
           57.69 - 27.78 log10 v    up to 118.3
           0.1                      beyond
    M(e) = 1                        e <= 5.79
           7.49 / (0.3 e + 1)^2     beyond

A display shows at most f_d = px_per_deg / 2 cycles per degree (Nyquist), so the share of an
agent's drawn detail the viewer can resolve is

    rho = min(1, H / f_d)^2

squared because what it scales is a pixel count, an area. The perceptual view salience is the area
salience times rho. There is no eye tracker: the gaze is a point held still on the screen (its
centre by default, as in the fixed foveated rendering of VR headsets), so an agent's retinal
velocity is the angular speed of its image. Angles are the eye's, not the camera's: a screen point
at NDC (x, y) is seen along (x / ex, y / ey, 1), with (ex, ey) the eye's projection -- the camera's
own in a headset, the display's angular size on a monitor.
"""
import numpy as np

V_LO, V_HI = 0.825, 118.3          # deg/s
E_FOVEA = 5.79                     # deg


def g_velocity(v):
    """Highest visible spatial frequency (cycles/deg) in the fovea at retinal velocity v (deg/s)."""
    v = np.asarray(v, np.float64)
    mid = 57.69 - 27.78 * np.log10(np.clip(v, V_LO, V_HI))
    return np.where(v <= V_LO, 60.0, np.where(v <= V_HI, mid, 0.1))


def m_eccentricity(e):
    """Its scaling at eccentricity e (deg): 1 in the fovea, cortical magnification beyond."""
    e = np.asarray(e, np.float64)
    return np.where(e <= E_FOVEA, 1.0, 7.49 / (0.3 * np.maximum(e, E_FOVEA) + 1.0) ** 2)


def acuity(v, e):
    return g_velocity(v) * m_eccentricity(e)


def eye_projection(vfov_deg, aspect):
    """(ex, ey) of an eye whose view of the screen spans vfov_deg vertically; aspect = width / height."""
    ey = 1.0 / np.tan(np.radians(vfov_deg) / 2)
    return ey / aspect, ey


def px_per_degree(height_px, ey):
    """Pixels per degree at the screen centre, height_px rows seen through ey = 1 / tan(vfov / 2)."""
    return 0.5 * height_px * ey * np.pi / 180.0


def rays(ndc, ex, ey):
    """Unit eye-space directions through screen points ndc (..., 2)."""
    ndc = np.asarray(ndc, np.float64)
    d = np.stack([ndc[..., 0] / ex, ndc[..., 1] / ey, np.ones(ndc.shape[:-1])], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def angle_deg(a, b):
    """Angle between unit vectors in degrees (atan2, accurate near 0)."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def eye_weight(ecc_deg, vel_deg_s, px_deg):
    """rho: the share of drawn detail the viewer resolves at this eccentricity and retinal velocity."""
    return np.minimum(1.0, acuity(vel_deg_s, ecc_deg) / (0.5 * px_deg)) ** 2


def perceptual_salience(area_sal, ndc, prev_ndc, dt, ex, ey, height_px, gaze=(0.0, 0.0)):
    """area_sal (projected-area or coverage salience) times rho, for agents seen at screen points
    ndc (n, 2) that were at prev_ndc one frame (dt seconds) earlier."""
    r = rays(ndc, ex, ey)
    ecc = angle_deg(r, rays(np.asarray(gaze, np.float64)[None, :], ex, ey))
    vel = angle_deg(r, rays(prev_ndc, ex, ey)) / dt
    return np.asarray(area_sal, np.float64) * eye_weight(ecc, vel, px_per_degree(height_px, ey))


def hold(rho, held, band=2.0):
    """Hysteresis on the weight: the held value moves to rho only when rho leaves [held / band,
    held * band] (NaN: nothing held yet). Under a moving camera rho drifts every frame, and steeply
    in the periphery; held, an agent's salience changes in steps instead, and the allocator stops
    re-deciding it every frame. band 1 follows rho exactly."""
    held = np.asarray(held, np.float64)
    move = np.isnan(held) | (rho > held * band) | (rho < held / band)
    return np.where(move, rho, held)


def pixel_weights(width, height, ex, ey, gaze=(0.0, 0.0)):
    """rho of a still image at every pixel, (height, width): the foveated image judge's weights."""
    x = (np.arange(width) + 0.5) / width * 2 - 1
    y = (np.arange(height) + 0.5) / height * 2 - 1
    ndc = np.stack(np.meshgrid(x, y), -1)
    ecc = angle_deg(rays(ndc, ex, ey), rays(np.asarray(gaze, np.float64)[None, None, :], ex, ey))
    return eye_weight(ecc, 0.0, px_per_degree(height, ey))
