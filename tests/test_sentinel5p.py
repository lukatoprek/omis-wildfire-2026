import netCDF4
import numpy as np
import pytest

from omisfire.config import load_config
from omisfire.geo import robust_sigma
from omisfire.sentinel5p import MOL_M2_TO_1E18_MOLEC_CM2, quality_mask, read_co

CFG = load_config().s5p


def test_qa_filter_drops_half_and_below():
    qa = np.array([0.0, 0.4, 0.5, 0.7, 1.0])
    co = np.ones(5)
    assert quality_mask(qa, co, CFG.qa_min).tolist() == [False, False, False, True, True]


def test_qa_filter_drops_missing_co():
    assert quality_mask(np.array([1.0]), np.array([np.nan]), CFG.qa_min).tolist() == [False]


def test_robust_sigma_is_scaled_mad():
    # median 3, absolute deviations 2, 1, 0, 1, 97 -> MAD 1
    assert robust_sigma(np.array([1.0, 2.0, 3.0, 4.0, 100.0])) == pytest.approx(1.4826)


def test_corrected_co_variable_is_read(tmp_path):
    path = tmp_path / "co.nc"
    shape = (1, 2, 3)
    with netCDF4.Dataset(path, "w") as ds:
        product = ds.createGroup("PRODUCT")
        for name, size in (("time", 1), ("scanline", 2), ("ground_pixel", 3), ("corner", 4)):
            product.createDimension(name, size)
        dims = ("time", "scanline", "ground_pixel")
        for name, value in (("latitude", 43.4), ("longitude", 16.7), ("qa_value", 1.0),
                            ("carbonmonoxide_total_column", 0.01),
                            ("carbonmonoxide_total_column_corrected", 0.02)):
            product.createVariable(name, "f4", dims)[:] = np.full(shape, value)
        product.createVariable("time_utc", str, ("time", "scanline"))[0, 0] = "2026-08-14T12:03:10Z"
        geo = product.createGroup("SUPPORT_DATA").createGroup("GEOLOCATIONS")
        for name in ("latitude_bounds", "longitude_bounds"):
            geo.createVariable(name, "f4", ("time", "scanline", "ground_pixel", "corner"))[:] = 0.0
    arrays = read_co(path, CFG)
    assert arrays["variable"] == "carbonmonoxide_total_column_corrected"
    assert arrays["co"][0, 0] == pytest.approx(0.02 * MOL_M2_TO_1E18_MOLEC_CM2, rel=1e-6)
