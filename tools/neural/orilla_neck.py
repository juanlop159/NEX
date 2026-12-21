"""Orilla's small-angle, single-anchor yaw field in interocular units."""
import math

import numpy as np


def _smooth(q):
    q = np.clip(q, 0, 1)
    return q*q*(3-2*q)


def _bound(magnitude, axis):
    # A 4 px step must still advance by at least 2.6 source pixels.
    # The lower envelope from both sides keeps zero anchors exactly fixed.
    rows = np.moveaxis(magnitude, axis, -1)
    ramp = 1.4*np.arange(rows.shape[-1])
    left = np.minimum.accumulate(rows-ramp, axis=-1)+ramp
    right = np.minimum.accumulate((rows+ramp)[..., ::-1], axis=-1)[..., ::-1]-ramp
    return np.moveaxis(np.minimum(left, right), -1, axis)


def extend(flow, grid, eye, degrees):
    """Extend inverse motion and feature support without exposing hidden faces."""
    cx, cy, d = eye
    y, x = np.indices(flow.shape[:2], dtype='f')
    u, v = (4*x+2-cx)/d, (4*y+2-cy)/d
    angle = math.radians(degrees)
    sine, cosine = math.sin(angle), math.cos(angle)
    # An outer ellipsoid carries the hair and beard past the NEX face rings.
    # Their shallow rim rotates about a vertical cervical axis behind the face.
    radius2 = (u/1.62)**2 + (v/2.12)**2
    support = _smooth((1-radius2)/.36)
    shell = .18 + .79*np.sqrt(np.maximum(0, 1-radius2))
    # head.nex stores camera depth plus four. Undo its rotation at the
    # continuous target x, avoiding raster rounding jitter near zero yaw.
    depth = grid[...,6]-4
    relief = _smooth((depth-.25)/.65)*_smooth((1.56-v)/.34)
    z = shell + relief*(.74*depth-shell)
    dx = d*((cosine-1)*u-sine*z)*support
    result = np.empty_like(flow, dtype='f')
    result[...,0] = -np.sign(sine)*_bound(_bound(np.abs(dx), 1), 0)
    result[...,1] = np.maximum(support, flow[...,1])
    result[...,2] = np.where(grid[...,6] > 0, result[...,1]*grid[...,4], support)
    return result
