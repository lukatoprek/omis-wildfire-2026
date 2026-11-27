# The 2026 Omiš wildfire in Sentinel-2, -3 and -5P data

On the evening of 13 August 2026 a wildfire spread from Lokva Rogoznica towards Omiš on the Croatian coast. This page follows it through three Copernicus missions: Sentinel-3 measured the heat of the fire at night, Sentinel-5P measured the carbon monoxide in its smoke the next day, and Sentinel-2 imaged the burn scar before, during and after. Each sensor sees something the others cannot, so together they cover the fire from ignition to the final burned area. The data is processed in Python (`src/omisfire`) into small static files that a single page draws without any map library or server.

**Live page:** https://lukatoprek.github.io/omis-wildfire-2026/

![The Sentinel-3 view at 22:17 CEST on 13 August 2026](docs/screenshots/desktop-sentinel-3.png)

## Findings

### Sentinel-3: the fire at night

Fire radiative power (FRP) from the SLSTR active-fire product. Totals come from the 1 km MWIR detections (`FRP_in`); the 500 m SWIR detections (`FRP_an`) are counted but never added to them.

| Over the fire (CEST) | Satellite | Fire pixels, MWIR / SWIR | Total FRP | Highest pixel |
|---|---|---|---|---|
| 13 Aug, 22:17 | Sentinel-3B | 15 / 33 | 2,461.1 MW | 1,376.0 MW |
| 13 Aug, 22:55 | Sentinel-3A [^1] | 11 / 29 | 1,712.5 MW | 468.3 MW |
| 14 Aug, 11:08 (day) | Sentinel-3A | 3 / 0 | 54.9 MW | 27.0 MW |
| 14 Aug, 22:29 | Sentinel-3A | 0 / 0 | no fire, clear sky | |

The fire was first reported at 20:15 CEST on 13 August. By the 11:08 pass the next morning only 2 % of the peak power remained, and the Croatian Firefighting Association (HVZ) reported no active flame at 12:00. The night pass at 22:29 saw the area under clear sky with no fire.

[^1]: Positions corrected by 2.8 km; see [Sentinel-3A position correction](#sentinel-3a-position-correction).

### Sentinel-5P: carbon monoxide in the smoke

Carbon monoxide within 30 km of the fire, compared with the regional background (150 to 400 km away) on the same orbit:

| Overpass (CEST) | Role | Above the background | In background spread |
|---|---|---|---|
| 13 Aug, 14:22 | before ignition | 0.00 × 10¹⁸ molecules/cm² | 0.0 σ |
| 14 Aug, 14:03 | fire day | +0.91 × 10¹⁸ molecules/cm² | +5.8 σ |

The background median was 1.94 × 10¹⁸ molecules/cm² on both days. On the fire day the highest pixel near the fire reached 7.29 × 10¹⁸, about two hours after the flames were reported out.

### Sentinel-2: the burn scar

Burn severity from the change in the Normalised Burn Ratio between 11 and 19 August (dNBR):

| Severity class (dNBR) | Area |
|---|---|
| Low (0.10 to 0.27) | 381.0 ha |
| Moderate-low (0.27 to 0.44) | 302.0 ha |
| Moderate-high (0.44 to 0.66) | 312.8 ha |
| High (0.66 and above) | 196.7 ha |
| **Total within the perimeter** | **1,192.5 ha** |

For comparison, SeaCras estimated about 1,030 ha from Sentinel-2, and HVZ gave an early estimate of about 900 ha at noon on 14 August. Our total is 16 % above the SeaCras figure. 381 ha of it is low severity, mostly at the edges of the scar; at moderate-low severity and above the area is 811.5 ha. The thresholds were not adjusted to match either reference.

Cross-check with Sentinel-3: 15 of the 29 Sentinel-3 pixel centres from the three fire passes fall inside the Sentinel-2 burn perimeter (Sentinel-3B 7 of 15, Sentinel-3A at 22:55 5 of 11, Sentinel-3A at 11:08 3 of 3). Every centre outside it lies within 1.35 km of the perimeter, less than the size of one pixel's footprint at the viewing angles involved. Along this coast a 1 km pixel often centres over the sea even when the fire is on land.

## Method

### Sentinel-3 SLSTR (fire radiative power)
- Products: `SL_2_FRP` non-time-critical, downloaded from the Copernicus Data Space Ecosystem by exact name.
- `-1` in an FRP variable means "not computed"; the product declares no fill value, so the reader turns it into a missing value.
- `FRP_in` (MWIR, 1 km), `FRP_an` and `FRP_bn` (SWIR, 500 m) describe overlapping detections of the same fire, so FRP is never summed across them. The page and the totals use `FRP_in` only.
- Detections are grouped by single-linkage clustering (3 km). The cluster nearest the fire's reference point is the Omiš fire. A separate small hotspot on the north coast of Brač, seen by Sentinel-3B at 22:17, forms its own cluster and is left out.
- The reference point is the FRP-weighted centre of the Omiš detections in the burning passes. Both map frames are centred on it.
- For each pass the pipeline checks whether the fire lies inside the product at all, and how cloudy it was. One downloaded frame (Sentinel-3A, 20:55 to 20:58 UTC) turned out not to cover the fire and is listed only as checked.
- On the map, each pixel's FRP is spread evenly over its 1 km footprint and the edges are softened by 250 m. The surface is in MW per km², adds up to the pass total, and a single isolated pixel keeps its own value.

### Sentinel-3A position correction

The Sentinel-3A night pass at 22:55 CEST placed the fire about 2 km north of where Sentinel-3B saw it 38 minutes earlier, over a valley that shows no burn at all in Sentinel-2. Several checks show that this is a position error in that pass, not something the fire did:

- **The product agrees with itself.** Every fire pixel's coordinates match the product's own 1 km geolocation grid (which includes terrain height) to within one pixel, in this pass and in the others.
- **It is not parallax.** Sentinel-3A viewed the fire at 47° from the west (satellite azimuth 276°). Terrain or height effects would displace the pixels east, along the line of sight. The actual shift is towards 21°, nearly due north, which is along the satellite's flight direction.
- **It is not one channel.** The independent 500 m SWIR detections in the same pass are shifted the same way (2.4 km north).
- **It affects the whole pass.** Every fire seen by both night passes is shifted in the same direction:

| Fire (Sentinel-3B position) | Sentinel-3A view angle | Shift north | Shift east |
|---|---|---|---|
| 46.38 N, 13.05 E | 33.3° | 2.02 km | 0.58 km |
| 44.09 N, 16.38 E | 45.6° | 2.67 km | 0.92 km |
| 43.74 N, 17.32 E | 49.1° | 2.49 km | 0.84 km |
| 43.36 N, 18.14 E | 51.9° | 3.43 km | 0.86 km |
| Omiš fire (not used) | 46.6° | 2.06 km | 0.80 km |

Fires 400 km apart cannot all move 2 to 3.4 km north-north-east in 38 minutes. The shift grows with the viewing angle, so it is largest towards the edge of the instrument's swath. The near-nadir Sentinel-3B pass and the daytime Sentinel-3A pass on 14 August both agree with the Sentinel-2 burn scar. The root cause inside the processing chain cannot be determined from the Level-2 product alone.

**Correction.** The pipeline measures the mean shift of the fires seen by both passes, leaving out the Omiš fire itself so that the correction does not depend on the observation it corrects. It then moves every Sentinel-3A 22:55 detection back by that amount: **2.65 km south and 0.80 km west**, from 4 fires. After the correction the Omiš fire in the two passes agrees to within 0.6 km, and the number of 22:55 pixel centres inside the burn perimeter rises from 0 to 5 of 11. The correction is recalculated on every build, recorded with its tie fires in `site/data/provenance.json`, stated in the map legend on the 22:55 tick, and marked in the page's product list.

### Sentinel-5P TROPOMI (carbon monoxide)
- Products: offline (`OFFL`) Level-2 CO from the Copernicus Data Space Ecosystem, using the stripe-corrected column `carbonmonoxide_total_column_corrected`.
- Only pixels with `qa_value` above 0.5 are used.
- The background is the median of good pixels 150 to 400 km from the fire. Its spread is the robust standard deviation (1.4826 × the median absolute deviation), which plumes elsewhere in the ring do not inflate.
- The enhancement is the median within 30 km of the fire minus the background median. The map draws each pixel as its real footprint polygon, coloured by its own enhancement.

### Sentinel-2 MSI (burn severity)
- Level-2A imagery from the `sentinel-2-c1-l2a` collection on Element84 Earth Search, read as cloud-optimised GeoTIFFs: only the pixels inside each map frame are downloaded.
- In this collection the reflectance offset is not applied to the stored values. Reflectance is computed with the scale and offset from each band's metadata (digital number × 0.0001 − 0.1), not hard-coded values.
- NBR uses bands B8A and B12 at 20 m. A pixel is masked when either date's scene classification (SCL) marks it as no data, defective, cloud shadow, water, cloud or cirrus. It is also masked when its near-infrared reflectance is below 0.05 on either date. That catches narrow stretches of the Cetina river that SCL does not mark as water, where the burn ratio is meaningless.
- Severity classes follow Key and Benson (2006) and the USGS FIREMON ranges. Pixels with dNBR of 0.10 or more count as burned.
- The perimeter keeps only connected burned patches of at least 1 ha that come within 1 km of a Sentinel-3 detection of this fire, so unrelated changes elsewhere in the frame (harvests, construction, other burns) are not counted.
- The regional background image is a mosaic of six tiles from the same 14 August pass. Their overlaps are cross-faded, because each tile is atmospherically corrected separately and the sea's tone steps slightly between tiles.

## Caveats
- FRP is the instantaneous radiated power at the moment of each overpass. With three snapshots it is not possible to estimate the total energy released or the biomass burned, and the page does not try.
- The Sentinel-3 map spreads each detection evenly over a square 1 km footprint. Real SLSTR footprints are rotated with the scan and grow towards the edge of the swath (about 1.3 km² at the 47° view of the 22:55 pass).
- Sentinel-3A positions at 22:55 are corrected as described above. The correction is a single mean shift from 4 other fires; the remaining disagreement for the Omiš fire is about 0.6 km.
- Sentinel-5P pixels are about 5.5 × 7 km at nadir and larger off-nadir; the 13 August pass saw the area at a large angle. There are few good-quality pixels over the sea, so the plume map is weighted towards land. A separate, larger fire about 70 km north-east in Bosnia and Herzegovina was also burning on 14 August; it lies well outside the 30 km radius used for the enhancement.
- The 14 August Sentinel-2 image shows smoke drifting south-west over the scar and the sea. It is kept as the morning-after image because it is a real observation of that morning.
- The dNBR severity classes are indicative only; there is no field calibration for this fire.

## Data sources and licence
- Sentinel-3 SLSTR fire radiative power and Sentinel-5P TROPOMI carbon monoxide: Copernicus Data Space Ecosystem (https://dataspace.copernicus.eu).
- Sentinel-2 Level-2A imagery: Element84 Earth Search (https://earth-search.aws.element84.com/v1), collection `sentinel-2-c1-l2a`.
- Contains modified Copernicus Sentinel data 2026.
- Every product used, with sensing times, processing baselines and SHA-256 checksums for the downloaded files, is listed in [`site/data/provenance.json`](site/data/provenance.json) and in the "Products used" list on the page.

## Credits
- Croatian Firefighting Association (HVZ): fire timeline and the early burned-area estimate.
- SeaCras: [earlier Sentinel-2 analysis of this fire](https://seacras.com/satellite-analysis-of-the-omis-mimice-wildfire-what-do-the-data-reveal-after-the-fire).
- Overpass and Overpass Mono typefaces, SIL Open Font License (`site/fonts/OFL.txt`).

## Licence
The code is released under the MIT licence (see `LICENSE`). Copernicus data remains subject to the Copernicus data licence.
