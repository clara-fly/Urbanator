from settings import WEST, NORTH, EAST, SOUTH, NX, NY, DLON, DLAT, DEV_THRESHOLD, DECAY_KM, MAX_KM
import numpy as np
import math
import matplotlib.pyplot as plt

# ---------------- SCORING ----------------
def nearby_development(developed):                                     # weighted count of developed squares within 20 km
    """For every square, add up developed squares within 20 km, each weighted by e^(-distance/5)."""
    near = np.zeros((NY, NX))                                          # running total for every square, starts at 0
    padded = np.pad(developed, MAX_KM)                                 # add a 20-square border of zeros around the map
    for dy in range(-MAX_KM, MAX_KM + 1):                              # every offset up/down, -20 to +20
        for dx in range(-MAX_KM, MAX_KM + 1):                          # every offset left/right, -20 to +20
            d = math.hypot(dx, dy)                                     # distance of this offset in km
            if d > MAX_KM: continue                                    # skip offsets past 20 km (the corners)
            w = math.exp(-d / DECAY_KM)                                # this offset's weight, e^(-d/5)
            near += w * padded[MAX_KM + dy : MAX_KM + dy + NY,         # the whole map shifted by (dy, dx)...
                               MAX_KM + dx : MAX_KM + dx + NX]         # ...times its weight, added to the total
    return near

def compute(stack, dev_frac):     
    """Calculate each square's 0-100 urbanization score: half from species count, half from distance to development."""                                     
                                                                        # build all score grids
    count = stack.sum(0)                                               # species per square
    developed = (dev_frac >= DEV_THRESHOLD).astype(float)              # 1 = developed square
    near = nearby_development(developed)
    ref = np.percentile(near[near > 1e-9], 99) if (near > 1e-9).any() else 1  # 99th percentile as "fully urban"
    sp_part = 50 * count / max(count.max(), 1)                         # species half: more species = higher
    px_part = 50 * (1 - np.clip(near / ref, 0, 1))                     # proximity half: less nearby = higher
    return dict(sp=sp_part, px=px_part, near=near, score=sp_part + px_part)  # bundle results

# ---------------- POPUP TABLE ----------------
def show_info(D, lat, lon, block=True):                                # popup for one square
    """Show a popup table for the square at the given coordinates: protection, owner, score, and species."""
    if not (WEST <= lon <= EAST and SOUTH <= lat <= NORTH): return print("  Outside Colorado box.")  # bounds check
    r, c = min(int((NORTH - lat) / DLAT), NY - 1), min(int((lon - WEST) / DLON), NX - 1)  # find the square
    idx = D["pidx"][r, c]                                              # protected polygon number (-1 = none)
    species = [D["names"][k] for k in np.flatnonzero(D["stack"][:, r, c])]  # species in this square
    score = D["score"][r, c]                                           # urbanization score
    rows = [["Coordinates", f"{lat:.5f}, {lon:.5f}"], ["Grid square (row, col)", f"{r}, {c}"]]  # basic info
    if idx >= 0:                                                       # protected land
        a = D["pattrs"][idx]                                           # its details
        rows += [["Status", "PROTECTED - building NOT allowed"], ["Owner", a["Own_Name"]],  # status + owner
                 ["Owner type", a["Own_Type"]], ["Manager", a["Mang_Name"]], ["Area name", a["Unit_Nm"]],  # more details
                 ["Designation", a["Des_Tp"]], ["Urbanization score", f"NOT ALLOWED (raw {score:.1f})"]]  # score blocked
    else: rows += [["Status", "Not protected"], ["Urbanization score", f"{score:.1f} / 100"]]  # buildable
    rows += [["  Species half (0-50)", f"{D['sp'][r, c]:.1f}  ({len(species)} species)"],  # species part
             ["  Proximity half (0-50)", f"{D['px'][r, c]:.1f}  (weighted nearby dev. {D['near'][r, c]:.2f})"],  # proximity part
             ["Square already developed", f"{D['dev'][r, c] * 100:.0f}%"]]  # how built-up it is now
    sp = species or ["None recorded"]                                  # species list (or placeholder)
    n = math.ceil(len(sp) / 3)                                         # rows needed for 3 columns
    grid = [[sp[j * n + i] if j * n + i < len(sp) else "" for j in range(3)] for i in range(n)]  # 3-column layout
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 3 + 0.3 * (len(rows) + n)),  # two stacked tables
                                 gridspec_kw={"height_ratios": [len(rows) + 1, n + 1]})  # sized to content
    for ax in (a1, a2): ax.axis("off")                                 # hide axes
    t1 = a1.table(cellText=rows, colLabels=["Item", "Value"], colWidths=[0.3, 0.7], cellLoc="left", loc="upper center")  # info table
    t2 = a2.table(cellText=grid, cellLoc="left", loc="upper center")   # species table
    for t in (t1, t2): t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.3)  # readable text
    a1.set_title("Urbanization assessment", loc="left", fontweight="bold")  # top title
    a2.set_title(f"Species in this square ({len(species)})", loc="left", fontweight="bold")  # bottom title
    fig.tight_layout()                                                 # tidy spacing
    plt.show() if block else fig.show()                                # wait, or open alongside the map
