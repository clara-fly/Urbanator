from setup import get_json, query_features, burn, WEST, NORTH, NX, NY, DLON, DLAT, SPECIES_URL, PADUS_URL, NLCD_URL, DEV_CLASSES, PRIORITY, PADUS_FIELDS, SUB
import numpy as np
import io
import matplotlib.pyplot as plt
import requests

# ---------------- LOAD DATA ----------------
def load_species():
    """Pick the best range layer for each species, download it, and return one yes/no grid per species."""                                                 
                                                                        # one yes/no grid per species                                                   
    options = {}                                                       # species -> {priority: (layer id, type)}
    for lyr in get_json(SPECIES_URL, {"f": "json"})["layers"]:         # every layer in the service
        name = " ".join(lyr["name"].split())                           # tidy double spaces
        if "historic" in name.lower(): continue                        # skip historic layers
        for p, suffix in enumerate(PRIORITY):                          # check each allowed layer type
            if name.endswith(suffix):                                  # layer matches this type
                options.setdefault(name[:-len(suffix)].strip(), {})[p] = (lyr["id"], suffix)  # group by species name
                break                                                  # stop checking types
    names, masks = [], []                                              # species labels and grids
    for i, (sp, o) in enumerate(sorted(options.items()), 1):           # each species, alphabetical
        lid, suffix = o[min(o)]                                        # best-priority layer for it
        print(f"  [{i}/{len(options)}] {sp} {suffix}", flush=True)     # progress message
        try: masks.append(burn(query_features(f"{SPECIES_URL}/{lid}")))  # download and grid it
        except Exception as e: print(f"    skipped ({e})"); continue  # skip a failed layer
        names.append(sp + ("" if suffix == "Overall Range" else f" ({suffix})"))  # label, noting non-overall layers
    return names, np.stack(masks)                                      # list + 3D array [species, row, col]

def load_protected():
    """Download protected land, mark which squares it covers, and keep each area's owner details."""                                             
                                                                        # protected-land grid + owner details
    info = get_json(PADUS_URL, {"f": "json"})                          # layer description
    codes = {f["name"]: {str(c["code"]): c["name"] for c in f["domain"]["codedValues"]}  # code -> full name (e.g. BLM)
             for f in info["fields"] if (f.get("domain") or {}).get("codedValues")}  # only fields that use codes
    feats = query_features(PADUS_URL, ",".join(PADUS_FIELDS))         # download polygons + fields
    attrs = [{k: codes.get(k, {}).get(str(v), str(v)) if v is not None else "-"  # decode each field
              for k, v in ((k, (f.get("properties") or {}).get(k)) for k in PADUS_FIELDS)} for f in feats]  # per polygon
    return burn(feats, numbered=True), attrs                           # grid of polygon numbers + details

def load_developed():                                                  
    """Download NLCD land cover and work out what fraction of each square is already built on."""
                                                                        # fraction of each square already built
    t_end = get_json(NLCD_URL, {"f": "json"})["timeInfo"]["timeExtent"][1]  # newest NLCD year available
    frac, T = np.zeros((NY, NX)), 150                                  # result grid, tile size in squares
    tiles = [(r, c) for r in range(0, NY, T) for c in range(0, NX, T)]  # split state into tiles
    for k, (r0, c0) in enumerate(tiles, 1):                            # each tile
        r1, c1 = min(r0 + T, NY), min(c0 + T, NX)                      # tile end row/col
        print(f"  NLCD tile {k}/{len(tiles)}", flush=True)             # progress message
        p = {"bbox": f"{WEST + c0*DLON},{NORTH - r1*DLAT},{WEST + c1*DLON},{NORTH - r0*DLAT}",  # tile box
             "bboxSR": 4326, "imageSR": 4326, "size": f"{(c1-c0)*SUB},{(r1-r0)*SUB}",  # lat/lon, pixel size
             "format": "tiff", "pixelType": "U8", "interpolation": "RSP_NearestNeighbor",  # raw class codes
             "time": t_end, "f": "image"}                              # newest year, return image bytes
        r = requests.get(f"{NLCD_URL}/exportImage", params=p, timeout=300); r.raise_for_status()  # download tile
        a = plt.imread(io.BytesIO(r.content), format="tiff")          # read image in memory (no file saved)
        a = a[..., 0] if a.ndim == 3 else a                            # keep one band
        h, w = (r1 - r0) * SUB, (c1 - c0) * SUB                        # expected size
        a = a[np.ix_(np.arange(h) * a.shape[0] // h, np.arange(w) * a.shape[1] // w)]  # force exact size
        frac[r0:r1, c0:c1] = np.isin(a, DEV_CLASSES).reshape(r1-r0, SUB, c1-c0, SUB).mean((1, 3))  # % developed per square
    return frac                                                        # developed fraction grid
