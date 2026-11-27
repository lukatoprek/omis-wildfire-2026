from datetime import datetime, timezone

import netCDF4
import numpy as np

from omisfire.config import load_config
from omisfire.sentinel3 import (
    STATUS_NOT_COVERED,
    Coverage,
    FirePixel,
    Pass,
    classify,
    frp_values,
    read_detections,
    s3_time,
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
