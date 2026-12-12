# Profile artwork

Use a separate `prefers-color-scheme` source for each theme. GitHub's `themed-picture` component replaces the whole media query when a visitor sets a fixed theme. Adding a reduced-motion condition to the same query can make GitHub select a static PNG even when the visitor has enabled animation.

The README embeds GIFs without pause controls. The first frame of each loop is also available as a static image in [dark](../assets/field-static.png) and [light](../assets/field-light-static.png) themes.

The disk curves behind the shadow and crosses the ring in front. Seven streams of ASCII characters follow projected orbits over a fixed field of type. The inner streams travel faster. Repeated groups of characters let the outer streams complete a fraction of an orbit in one loop. Four highlights follow the arcs of light. Three trails drift inward, including letters from the surname. The name, handle and university stay still.

Each 1120 × 480 GIF contains 200 frames at 25 fps and loops every eight seconds. Both themes use the same motion with a fixed palette for each theme. The dark version uses silver and amber on black. The light version uses graphite and ochre on white.

## Regenerate the artwork

Run these commands from the repository root with Python 3.11 or newer.

```sh
python -m pip install -r requirements.txt
python scripts/render.py
```

Edit `profile.json` for the name, subtitle, or animation timing. The renderer writes the two GIFs, static PNGs, and provenance record into `assets/`. Font licensing is in `fonts/OFL.txt`.

Use `python scripts/render.py --stills` to preview the PNGs. The renderer draws the scene locally from the bundled font and a fixed random seed. The lensing model is an artistic approximation.
