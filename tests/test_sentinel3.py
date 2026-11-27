from datetime import datetime, timezone

import netCDF4
import numpy as np
import pytest

from omisfire.config import load_config
from omisfire.sentinel3 import (
    STATUS_NOT_COVERED,
    Coverage,
    FirePixel,
    Pass,
    classify,
    frp_density,
    frp_values,
    measure_offset,
    read_detections,
    s3_time,
    shift_pixels,
    split_clusters,
)

T0 = datetime(2026, 8, 13, 20, 17, tzinfo=timezone.utc)
CFG = load_config().s3


def pixel(lat: float, lon: float, frp: float = 10.0) -> FirePixel:
    return FirePixel(lat, lon, frp, T0, "vegetation_fire")


def test_minus_one_frp_becomes_nan():
    values = frp_values(np.array([-1.0, 0.0, 27.03]))
    assert np.isnan(values[0])
    assert values[1] == 0.0
    assert values[2] == 27.03


def test_reader_converts_minus_one_and_time(tmp_path):
    path = tmp_path / "FRP_in.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("fires", 2)
        for name, dtype, data in (("latitude", "f8", [43.42, 43.43]), ("longitude", "f8", [16.77, 16.78]),
                                  ("FRP_MWIR", "f8", [-1.0, 468.34]),
                                  ("time", "i8", [839969750697976, 839969750697976]),
                                  ("classification", "u1", [4, 1])):
            ds.createVariable(name, dtype, ("fires",))[:] = data
        ds["classification"].setncattr("flag_masks", np.array([1, 2, 4], dtype="u1"))
        ds["classification"].setncattr("flag_meanings", "vegetation_fire onshore_gas_flare offshore_gas_flare")
    with netCDF4.Dataset(path) as ds:
        pixels = read_detections(ds, "FRP_MWIR")
    assert np.isnan(pixels[0].frp_mw)
    assert pixels[1].frp_mw == 468.34
    assert pixels[0].classification == "offshore_gas_flare"


def test_time_is_microseconds_since_2000():
    assert s3_time(0) == datetime(2000, 1, 1, tzinfo=timezone.utc)
    assert s3_time(839969750697976) == datetime(2026, 8, 13, 20, 55, 50, 697976, tzinfo=timezone.utc)


def test_frp_total_takes_one_file_only():
    p = Pass("S3B_SL_2_FRP____20260813T201627_20260813T201927", Coverage(0.3), {"in": 2, "an": 1, "bn": 0})
    p.omis = {"in": [pixel(43.42, 16.77, 10.0), pixel(43.43, 16.78, 20.0)],
              "an": [pixel(43.42, 16.77, 100.0)], "bn": []}
    assert p.frp_total_mw == 30.0
    assert p.n_px == {"in": 2, "an": 1, "bn": 0}


def test_brac_hotspot_is_a_separate_cluster():
    omis = [pixel(43.420, 16.770), pixel(43.425, 16.780), pixel(43.430, 16.765)]
    brac = [pixel(43.371, 16.602), pixel(43.375, 16.610)]   # about 12-14 km south-west
    fire, others = split_clusters(brac + omis, 43.423, 16.771, CFG.cluster_link_km)
    assert sorted(fire, key=lambda p: p.lat) == sorted(omis, key=lambda p: p.lat)
    assert len(others) == 1 and len(others[0]) == 2


def test_far_product_is_not_covered():
    p = Pass("S3A_SL_2_FRP____20260813T205508_20260813T205808", Coverage(nearest_km=22.9), {"in": 170})
    p.omis = {"in": [], "an": [], "bn": []}
    assert classify(p, peak_total_mw=2461.0, cfg=CFG) == STATUS_NOT_COVERED


def test_density_surface_keeps_total_frp_and_lone_pixel_value():
    # 20 m cells: a 1 km footprint is 50 x 50 cells. Two pixels well inside a 400 x 300 grid.
    density = frp_density(np.array([100.0, 250.0]), np.array([150.0, 150.0]), np.array([300.0, 40.0]),
                          (300, 400), res_m=20.0, footprint_km=1.0, soften_m=0.0)
    assert density.sum() * 0.02 ** 2 == pytest.approx(340.0)
    assert density[150, 100] == pytest.approx(300.0)     # MW over 1 km2 = MW per km2
    softened = frp_density(np.array([100.0]), np.array([150.0]), np.array([300.0]),
                           (300, 400), res_m=20.0, footprint_km=1.0, soften_m=250.0)
    assert softened.sum() * 0.02 ** 2 == pytest.approx(300.0, rel=1e-6)


def test_coregistration_uses_shared_fires_and_skips_the_fire_under_study():
    spec = load_config().s3.coregistration[0]
    reference = [pixel(43.0, 17.0, 50.0), pixel(44.0, 16.0, 50.0), pixel(45.0, 15.0, 50.0), pixel(43.42, 16.77, 900.0)]
    target = shift_pixels(reference[:3], 2.5, 0.8) + shift_pixels(reference[3:], 9.0, 9.0)  # the Omiš fire disagrees
    co = measure_offset(target, reference, spec, link_km=3.0, exclude=(43.42, 16.77, 15.0))
    assert len(co.ties) == 3
    assert co.north_km == pytest.approx(2.5, abs=0.01)
    assert co.east_km == pytest.approx(0.8, abs=0.01)
