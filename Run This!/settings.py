import math                                                        # standard library: in-memory bytes, math
import numpy as np                                                     # grid math
import requests                                                        # talks to the ArcGIS servers
from matplotlib.path import Path                                       # point-in-polygon test (part of matplotlib)

# ---------------- SETTINGS ----------------
WEST, EAST, SOUTH, NORTH = -109.0603, -102.0415, 36.9925, 41.0034      # Colorado treated as a box
LAT_MID = (SOUTH + NORTH) / 2                                          # middle latitude, used to size squares
DLAT = 1 / 111.32                                                      # 1 km in degrees of latitude
DLON = 1 / (111.32 * math.cos(math.radians(LAT_MID)))                  # 1 km in degrees of longitude
NX, NY = math.ceil((EAST - WEST) / DLON), math.ceil((NORTH - SOUTH) / DLAT)  # number of columns, rows
XS = WEST + (np.arange(NX) + 0.5) * DLON                                # longitude of each square's center
YS = NORTH - (np.arange(NY) + 0.5) * DLAT                              # latitude of each square's center (north -> south)
SPECIES_URL = "https://services5.arcgis.com/ttNGmDvKQA7oeDQ3/arcgis/rest/services/CPWSpeciesData/FeatureServer"  # CPW species
PADUS_URL = "https://services.arcgis.com/v01gqwM5QqNysAAi/ArcGIS/rest/services/PADUS3_0FederalFeeManagers_Authoritative/FeatureServer/0"  # protected land
NLCD_URL = "https://di-nlcd.img.arcgis.com/arcgis/rest/services/USA_NLCD_Annual_LandCover/ImageServer"  # land cover
PRIORITY = ["Breeding Range","Overall Range", "HUC 12 Presence"]      # species layer preference, best first
DEV_CLASSES = (22, 23, 24)                                             # NLCD low/medium/high intensity developed
DEV_THRESHOLD = 0.25                                                   # square is "developed" if >=25% built
DECAY_KM, MAX_KM = 5.0, 20                                             # weight = e^(-d/5), ignore beyond 20 km
SUB = 5                                                                # NLCD samples per km (~200 m spacing)
PADUS_FIELDS = ["Own_Name", "Own_Type", "Mang_Name", "Unit_Nm", "Des_Tp"]  # protected-land details we keep
GREEN = (0.12, 0.48, 0.2)                                              # protected-land color (RGB)

# ---------------- DOWNLOAD HELPERS (kept in memory, nothing saved to disk) ----------------
def get_json(url, params):  
    """Download data from a URL and return it as a Python dictionary, stopping if the server reports an error."""                                        
                                                                       # GET a URL and return its JSON
    r = requests.get(url, params=params, timeout=180)                  # send request
    r.raise_for_status()                                               # stop on HTTP errors
    data = r.json()                                                    # parse JSON
    if "error" in data: raise RuntimeError(data["error"])              # stop on ArcGIS errors
    return data                                                        # hand back the result

def query_features(layer_url, fields=""):
    """Download every shape in an ArcGIS layer that touches the Colorado box, one page at a time."""                          
                                                                        # download all polygons in the Colorado box
    params = {"where": "1=1", "geometry": f"{WEST},{SOUTH},{EAST},{NORTH}",  # everything inside the box
              "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,  # box and output in lat/lon
              "outFields": fields, "maxAllowableOffset": 0.003,        # attributes wanted; simplify shapes ~300 m
              "resultRecordCount": 2000, "f": "geojson"}               # 2000 per page, GeoJSON format
    feats, offset = [], 0                                              # results list, page position
    while True:                                                        # keep paging until done
        params["resultOffset"] = offset                                # which page to get
        data = get_json(f"{layer_url}/query", params)                  # fetch page
        batch = data.get("features") or []                             # features on this page
        feats += batch                                                 # add to results
        more = data.get("exceededTransferLimit") or (data.get("properties") or {}).get("exceededTransferLimit")  # server says more exist?
        if not batch or (len(batch) < 2000 and not more): return feats  # last page reached
        offset += len(batch)                                           # move to next page

def span(pts):
    """Find which rows and columns of the grid a shape's bounding box covers."""                                                      
                                                                         # grid rows/cols covered by a set of points                                                         
    c0, c1 = np.searchsorted(XS, [pts[:, 0].min(), pts[:, 0].max()])   # first/last column inside
    r0, r1 = np.searchsorted(-YS, [-pts[:, 1].max(), -pts[:, 1].min()])  # first/last row inside
    return r0, r1, c0, c1                                              # row and column range

def burn(feats, numbered=False):
    """Mark which grid squares fall inside each shape (yes/no, or the shape's number), with holes cut out."""
                                                                         # paint polygons onto the 1 km grid
    out = np.full((NY, NX), -1) if numbered else np.zeros((NY, NX), bool)  # polygon number per square, or yes/no
    for i, f in enumerate(feats):                                      # each polygon feature
        g = f.get("geometry") or {}                                    # its shape
        polys = {"Polygon": [g.get("coordinates")], "MultiPolygon": g.get("coordinates")}.get(g.get("type")) or []  # list of polygons
        polys = [[np.asarray(r) for r in (p or []) if len(r) > 2] for p in polys]  # each polygon = its own list of rings (outer edge + holes)
        polys = [p for p in polys if p]                                # drop polygons with no usable ring
        if not polys: continue                                         # nothing to draw
        R0, R1, C0, C1 = span(np.vstack([r for p in polys for r in p]))  # feature's grid window
        if R0 >= R1 or C0 >= C1: continue                              # too small / outside grid
        inside = np.zeros((R1 - R0, C1 - C0), bool)                    # local yes/no window for the whole feature
        for rings in polys:                                            # each polygon (a MultiPolygon part)
            part = np.zeros_like(inside)                               # this polygon on its own
            for ring in rings:                                         # its outer edge and holes
                r0, r1, c0, c1 = span(ring)                            # ring's own window
                if r0 >= r1 or c0 >= c1: continue                      # skip tiny rings
                gx, gy = np.meshgrid(XS[c0:c1], YS[r0:r1])             # square centers in that window
                hit = Path(ring).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)  # centers inside ring
                part[r0 - R0:r1 - R0, c0 - C0:c1 - C0] ^= hit          # flip = holes cancel out, but only within this polygon
            inside |= part                                             # parts combine as a union, so overlaps stay filled
        if numbered: out[R0:R1, C0:C1][inside] = i                     # store polygon number
        else: out[R0:R1, C0:C1] |= inside                              # mark as present
    return out                                                         # finished grid                                                       # finished grid
