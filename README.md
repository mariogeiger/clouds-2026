# clouds 2026

Wind blows over the Matterhorn; the moist air it lifts cools and condenses into clouds; their
rain and snow fall on a forest that grows, seeds and dies by the weather, and breathes moisture
back into the air. All of it simulated as it happens on your GPU, in the browser, with WebGPU.

**Live: <https://clouds-2026.geiger.ink/>**, in any browser with WebGPU.

It is the 2026 version of *clouds*, Gil Badel and Mario Geiger's computing project of the EPFL
physics section in 2013 (live at <https://clouds-2013.geiger.ink/>): the same idea, a thousand
times more of everything.

| | 2013 | 2026 |
|---|---|---|
| Air | 30³ = 27 000 cells | 300³ = 27 000 000 cells of 50 m, a 15 km cube |
| Wind | potential flow | anelastic Euler equations: buoyancy, pressure solved by multigrid each step |
| Water | humidity, condensation | moist thermodynamics, saturation adjustment, Kessler rain and snow, evaporation |
| Ground | 30 × 30 cells, a mountain made by hand | the Matterhorn from Copernicus GLO-30, 25 m; the Alps around it, 150 m |
| Plants | 900 cells of beech, palm and bush | 1 000 000 stands of spruce, larch, Swiss stone pine and alpenrose, up to 3 million trees |
| Light | OpenGL | ray-marched clouds lit through their depth, a physical sky, a sun that moves |

## The simulation

The atmosphere (`src/atmosphere.rs`, `shaders/`) is an anelastic moist atmosphere on a
staggered grid: the wind on the cells' faces, and in each cell the liquid-water potential
temperature θl, the total water qt and the precipitation qr. Each step of 2 s carries them
semi-Lagrangian along the wind, finds the cloud by saturation adjustment (over water, over ice
below −20 °C), turns cloud into rain or snow (Kessler) and lets it fall, evaporate or land,
adds buoyancy, and projects the wind onto mass conservation, ∇·(ρ0 u) = 0, by a cell-centred
finite-volume multigrid that sees the terrain (`src/pressure.rs`). The air enters from upwind
with the sounding the sliders set (`src/sounding.rs`), and the sun heats the ground.

The forest (`src/forest.rs`, `shaders/ecology.wgsl`, `shaders/species.wgsl`) is a grid of 15 m
cells, each holding a stand of one species or none. A stand thrives as its cell suits it, by the
summer air temperature the simulation gives at its altitude, the precipitation that falls on it
and the slope of its ground; it grows, seeds its neighbours (upwind seeds carried by the wind,
arolla seeds by nutcrackers far away), and dies. Its crowns turn part of the sun's heat at the
ground into transpired water vapour, which feeds the clouds. The treeline settles near 2300 m,
as around Zermatt, and climbs when you warm the air.

The renderer (`src/render/`) draws a physical sky (Hillaire's atmosphere), the terrain, the
trees near the eye, and the clouds ray marched through the saturation excess the simulation
writes, with the sub-grid fluctuations no grid resolves, lit through their optical depth
toward the sun with multiple-scattering octaves.

The page (`web/`) fits the visitor's GPU. It times a frame's steps there, drawing nothing,
and takes the largest grid whose steps fit 10 ms, a step costing as its cells; the device
remembers it (200³ on an RTX 5080 today), and the Grid control or `?n=` chooses otherwise.
It draws fewer pixels while frames come slower than 25 a second. On a touch screen, drag to
turn, two fingers to move, pinch to zoom; on a small one, the controls fold away. On a
keyboard, as in 2013: W A S D move, Q E turn, R F tilt, + − zoom, 1 to 6 the views.

## Building

```sh
./build      # the static site, into target/web (needs the wasm32-unknown-unknown target)
./publish    # builds and puts it on clouds-2026.geiger.ink
cargo test --release
cargo run --release --bin shot -- shot.png 300 1800 aerial   # a picture after an hour, natively
cargo run --release --bin check -- 300                       # the solver's diagnostics
```

`tools/dem.py` makes `data/*.dem` from Copernicus GLO-30.

## Credits

Terrain: Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH
2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.

Code: MIT licence (`LICENSE`).
