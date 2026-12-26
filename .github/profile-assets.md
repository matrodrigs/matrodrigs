# Profile artwork

Use a separate `prefers-color-scheme` source for each theme. GitHub's `themed-picture` component replaces the whole media query when a visitor sets a fixed theme. Adding a reduced-motion condition to the same query can make GitHub select a static PNG even when the visitor has enabled animation.

The README uses animated banners. Static versions of the first frame are available at twice the resolution in [dark](../assets/horizon.png) and [light](../assets/horizon-light.png) themes.

The disk curves behind the shadow and crosses the ring in front. Eleven streams of ASCII characters follow projected orbits over a fixed field of type. The inner streams travel faster. Repeated groups of characters let the outer streams complete a fraction of an orbit in one loop. The last letters of each name break into two trails that drift toward the disk. The handle and university stay still.

Each 1120 × 480 GIF contains 200 frames at 25 fps and loops every eight seconds. Both themes use the same motion with a fixed palette for each theme. The dark version uses silver and amber on black. The light version uses graphite and copper on white.

The project links below the banner use native text and inline code. GitHub styles them for the selected theme.

## Regenerate the artwork

Run these commands from the repository root with Python 3.11 or newer.

```sh
python -m pip install -r requirements.txt
python scripts/render.py
```

Edit `profile.json` for the name, handle, university or animation timing. The renderer writes the two GIFs, static PNGs and [provenance record](../assets/provenance.json) into `assets/`. Adjust the trail positions in `scripts/identity.py` if the name length changes.

Use `python scripts/render.py --stills` to preview the PNGs. The renderer draws the scene locally from the [bundled font](../fonts/OFL.txt) and a fixed random seed. The lensing model is an artistic approximation.
