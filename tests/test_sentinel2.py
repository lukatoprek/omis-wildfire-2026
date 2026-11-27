import numpy as np
import pytest

from omisfire.config import load_config
from omisfire.fetch.earthsearch import scale_offset
from omisfire.sentinel2 import area_ha, invalid_mask, nbr, reflectance, severity_classes

CFG = load_config().s2
ITEM = {"assets": {"nir08": {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}}}


def test_metadata_offset_turns_dn_1000_into_zero_reflectance():
    scale, offset = scale_offset(ITEM, "nir08")
    values = reflectance(np.array([1000, 3000], dtype=np.uint16), scale, offset)
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(0.2)


def test_dn_zero_is_no_data():
    assert np.isnan(reflectance(np.array([0], dtype=np.uint16), 0.0001, -0.1)[0])


def test_nbr_is_nan_without_positive_denominator():
    result = nbr(np.array([0.3, 0.0, -0.05]), np.array([0.1, 0.0, 0.02]))
    assert result[0] == pytest.approx(0.5)
    assert np.isnan(result[1]) and np.isnan(result[2])


def test_dnbr_class_boundaries():
    dnbr = np.array([0.0999, 0.10, 0.2699, 0.27, 0.4399, 0.44, 0.6599, 0.66, 1.2, np.nan])
    assert severity_classes(dnbr, CFG.severity).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 0]


def test_area_is_pixel_count_times_four_hundredths_of_a_hectare():
    assert area_ha(25, CFG.pixel_area_ha) == pytest.approx(1.0)
    assert area_ha(29857, CFG.pixel_area_ha) == pytest.approx(1194.28)


def test_dark_water_is_masked_even_when_scl_misses_it():
    scl = np.array([5, 5, 6, 4])                      # bare soil, bare soil, water, vegetation
    nir = np.array([-0.005, 0.12, 0.30, np.nan])      # river at the noise floor, burnt ground, -, no data
    assert invalid_mask(scl, CFG.mask_scl_classes, nir, CFG.dark_nir_max).tolist() == [True, False, True, True]
