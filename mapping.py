from setup import WEST, EAST, NORTH, SOUTH, NX, NY, DLON, DLAT, LAT_MID, GREEN
from load_data import load_species, load_protected, load_developed
from scoring_table import compute, show_info
import numpy as np
import matplotlib.pyplot as plt
import math
# ---------------- MAP ----------------
def show_map(D):                                                       
    """Draw the Colorado map: gray by score, protected land in green, clickable squares."""
                                                                       # statewide map
    fig, ax = plt.subplots(figsize=(13, 8.5))                          # window size
    gray = 1 - D["score"] / 100                                        # score -> brightness (0 = white, 100 = black)
    img = np.dstack([gray, gray, gray])                                # grayscale as an RGB picture

    protected = D["pidx"] >= 0                                         # collect protected squares (value >= 0)
    blend_alpha = np.where(protected, 0.3, 1.0)                        # gives opacity for the green overlay
    blended = img * (1 - blend_alpha[..., None]) + np.asarray(GREEN) * blend_alpha[..., None]
    img[protected] = blended[protected]

    ax.imshow(img, extent=[WEST, WEST + NX * DLON, NORTH - NY * DLAT, NORTH], interpolation="nearest")  # draw it
    ax.set_xlim(WEST, EAST); ax.set_ylim(SOUTH, NORTH)                 # trim to the box
    ax.set_aspect(1 / math.cos(math.radians(LAT_MID)))                 # keep squares looking square
    ax.set_title("Colorado urbanization score (click a square for details)")  # title
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")              # axis labels

    scale = plt.cm.ScalarMappable(cmap="Greys", norm=plt.Normalize(0, 100))  # 0-100 gray scale for the legend
    fig.colorbar(scale, ax=ax, fraction=0.03).set_label("Score: 0 = white (low danger), 100 = black (high danger)")  # scale legend
    ax.plot([], [], "s", color=GREEN, markersize=12, label="Protected land - no building")  # green legend entry
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07))        # show it under the map

    def click(e):                                                      
        """When the map is left-clicked, open the popup for the square that was clicked."""  
                                                                       # runs when you click the map
        tb = getattr(fig.canvas, "toolbar", None)                      # zoom/pan toolbar
        if e.inaxes is ax and e.button == 1 and not (tb and tb.mode): show_info(D, e.ydata, e.xdata, block=False)  # left-click = popup
    fig.canvas.mpl_connect("button_press_event", click)                # hook up clicks

    plt.savefig("figure1.png", dpi=200, bbox_inches="tight")
    plt.show()                                                         # display until closed

# ---------------- MAIN ----------------
def main():                                                            
    """Load all the data, compute the scores, then run the menu until the user quits."""
                                                                    # program start
    print("Loading species...");
    names, stack = load_species()                                      # CPW (species) data

    print("Loading protected land...");
    pidx, pattrs = load_protected()                                    # PAD-US (protected areas) data

    print("Loading developed land...");
    dev = load_developed()                                             # NLCD (developed land) data

    D = dict(names=names, stack=stack, pidx=pidx, pattrs=pattrs, dev=dev, **compute(stack, dev))  # everything in one dict

    print(f"Ready: {NX} x {NY} squares, {len(names)} species.")        # done loading
    
    while True:                                                        # menu loop
        ch = input("\n1 = look up coordinates, 2 = show map, q = quit: ").strip().lower()  # ask user
        if ch == "1":                                                  # coordinate lookup
            try: lat, lon = map(float, input("lat, lon (e.g. 39.7555, -105.2211): ").replace(",", " ").split())  # read numbers
            except ValueError: print("  Enter two numbers."); continue  # bad input
            show_info(D, lat, lon)                                     # popup table
        elif ch == "2": show_map(D)                                    # map
        elif ch == "q": break                                          # exit

if __name__ == "__main__": main()                                      # run when started directly
