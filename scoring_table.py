from setup import WEST, NORTH, EAST, SOUTH, NX, NY, DLON, DLAT, DEV_THRESHOLD, DECAY_KM, MAX_KM
import numpy as np
import math
import matplotlib.pyplot as plt

# ---------------- SCORING ----------------
def convolve(a, k):
    """For every square, add up the surrounding squares multiplied by their weights (a fast FFT shortcut)."""                                                    
                                                                        # sum of k-weighted neighbors (via FFT, fast)
    s = (a.shape[0] + k.shape[0] - 1, a.shape[1] + k.shape[1] - 1)     # padded size
    out = np.fft.irfft2(np.fft.rfft2(a, s) * np.fft.rfft2(k, s), s)    # multiply in frequency space
    h = k.shape[0] // 2                                                # kernel radius
    return np.clip(out[h:h + a.shape[0], h:h + a.shape[1]], 0, None)   # crop back to grid, remove tiny negatives

def compute(stack, dev_frac):     
    """Calculate each square's 0-100 urbanization score: half from species count, half from distance to development."""                                     
                                                                        # build all score grids
    count = stack.sum(0)                                               # species per square
    developed = (dev_frac >= DEV_THRESHOLD).astype(float)              # 1 = developed square
    y, x = np.mgrid[-MAX_KM:MAX_KM + 1, -MAX_KM:MAX_KM + 1]            # offsets within 20 km
    d = np.hypot(x, y)                                                 # distance in km
    near = convolve(developed, np.where(d <= MAX_KM, np.exp(-d / DECAY_KM), 0))  # e^(-d/5) weighted, 0 past 20 km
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
