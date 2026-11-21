import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gt_baseline.evaluation import (contact_coverage, derivative, foot_sliding,
    gmr_ground_offset_bias, ground_penetration, joint_dynamics, joint_limits, mass_weighted_com,
    pelvis_relative_mpjpe, rms, root_comparison)


def test_root_velocity_alignment_scale_and_endpoint():
    fps = 10
    idx = np.arange(21)
    t = idx / fps
    gt = np.stack((t, np.zeros_like(t), np.zeros_like(t)), axis=1)
    pred = 0.9 * gt + [9, -2, 3]
    x = root_comparison(pred, gt, fps, idx, np.ones(len(idx), bool), .9)
    assert x["root_rmse_scale_corrected_m"] == pytest.approx(0, abs=1e-14)
    assert x["root_rmse_raw_m"] > 0
    assert x["endpoint_error_raw_m"] == pytest.approx(.2)
    assert x["endpoint_horizontal_error_raw_m"] == pytest.approx(.2)
    assert x["root_velocity_rmse_raw_mps"] == pytest.approx(.1)
    assert x["root_velocity_rmse_scale_corrected_mps"] == pytest.approx(0, abs=1e-14)
    assert root_comparison(gt + [5,4,3], gt, fps, idx, np.ones(len(idx),bool))["root_rmse_raw_m"] == pytest.approx(0)


def test_derivatives_and_angular_wrap():
    fps = 30
    idx = np.arange(91)
    t = idx / fps
    q = np.stack((t, t*t, t**3/6),axis=1)
    acc, jerk = joint_dynamics(q, fps, idx, np.ones(len(idx),bool))
    assert rms(acc[:,0]) == pytest.approx(0, abs=1e-10)
    assert np.nanmedian(acc[:,1]) == pytest.approx(2)
    assert np.nanmedian(jerk[:,2]) == pytest.approx(1,rel=1e-8)
    wrapped = (4*t + np.pi) % (2*np.pi) - np.pi
    a,j = joint_dynamics(wrapped[:,None],fps,idx,np.ones(len(idx),bool))
    assert rms(a) == pytest.approx(0,abs=1e-8)
    assert rms(j) == pytest.approx(0,abs=1e-6)


def test_invalid_frame_gap_is_not_bridged():
    idx = np.array([0,1,2,3,8,9,10,11])
    x = np.stack((idx.astype(float),np.zeros(len(idx)),np.zeros(len(idx))),axis=1)
    v = derivative(x,1,idx,np.ones(len(idx),bool))
    assert np.allclose(v[:,0],1)
    assert np.isnan(derivative(x,1,idx,np.array([1,1,0,0,1,1,1,1],bool),2)[:4]).all()


def test_contact_sliding_and_empty_contact():
    idx = np.arange(8)
    feet = np.zeros((8,2,3))
    feet[:,1,0] = idx*.1
    stance = np.ones((8,2),bool)
    stance[4:6] = False
    coverage = contact_coverage(stance,10,idx,np.ones(8,bool))
    assert coverage["flight_fraction"] == pytest.approx(.25)
    assert coverage["left_contact_fraction"] == pytest.approx(.75)
    assert coverage["valid_stance_transitions"] == 8
    sliding,n,_ = foot_sliding(feet,stance,10,idx,np.ones(8,bool))
    assert n == 8 and sliding == pytest.approx(.5)
    empty,n,_ = foot_sliding(feet,np.zeros_like(stance),10,idx,np.ones(8,bool))
    assert np.isnan(empty) and n == 0


def test_physical_com_penetration_limits_and_mpjpe():
    positions = np.array([[[0,0,0],[2,0,0]]],float)
    assert mass_weighted_com(positions,[1,3])[0,0] == pytest.approx(1.5)
    depth,fraction = ground_penetration(np.array([[.1,-.02],[.2,.1]]),0,np.array([1,1],bool))
    assert depth == pytest.approx(.02) and fraction == pytest.approx(.25)
    count,fraction,max_mag,samples = joint_limits(np.array([[0,2.2],[0,-2.1]]),
        np.array([[-1,1],[-2,2]]),np.array([1,1],bool),np.array([1,1],bool))
    assert (count,samples) == (2,4) and fraction == pytest.approx(.5) and max_mag == pytest.approx(.2)
    gt = np.zeros((2,3,3)); pred=gt+5
    assert pelvis_relative_mpjpe(pred,gt,np.array([1,1],bool)) == pytest.approx(0)


def test_unscaled_ground_offset_bias_sign_and_magnitude():
    assert gmr_ground_offset_bias(2.7025568962097126, .9) == pytest.approx(.27025568962097113)
    assert gmr_ground_offset_bias(-2.211944913864135, .9) == pytest.approx(-.22119449138641345)
    with pytest.raises(ValueError):
        gmr_ground_offset_bias(1.0, 0.0)


def test_ground_reference_translation_invariance_and_frozen_bias():
    root_z = np.array([2.8, 2.9, 3.1])
    ground_z = 2.1
    shift = 5.0
    scale = .9
    # Scaling both root and ground before subtraction is origin invariant.
    scale_consistent = scale * root_z - scale * ground_z
    np.testing.assert_allclose(scale * (root_z + shift) - scale * (ground_z + shift),
                               scale_consistent, atol=1e-12)
    # The frozen B0 convention subtracts the unscaled offset after scaling.
    # Its origin dependence is exactly the documented bias change.
    frozen = scale * root_z - ground_z
    shifted_frozen = scale * (root_z + shift) - (ground_z + shift)
    np.testing.assert_allclose(shifted_frozen - frozen, (scale - 1) * shift, atol=1e-12)
    assert gmr_ground_offset_bias(ground_z + shift, scale) - gmr_ground_offset_bias(ground_z, scale) == pytest.approx((1-scale)*shift)
    soles = np.array([[.02, -.01], [.04, -.03]])
    assert ground_penetration(soles, 0, np.ones(2,bool)) == pytest.approx(
        ground_penetration(soles + shift, shift, np.ones(2,bool)))
