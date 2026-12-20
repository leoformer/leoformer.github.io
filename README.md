# LEOFormer website

Project page for "LEOFormer: Graph Transformer-Empowered Ergodic Beamspace Precoding for Cooperative LEO Satellites" (Jalal Jalali and Mostafa Darabi, JuliaSpace LLC). Served by GitHub Pages at https://leoformer.github.io.

- `index.html`, `css/site.css`: the page, in the style of the LUMEN site.
- `js/engine.js`: the in-browser simulator, a scaled-down JavaScript copy of Part 1 of `assets/leoformer_sim.py` (channel model, S-MRT, S-RZF, stochastic WMMSE with the shared-factorization update, ergodic rate). It matches the Python code to about 1e-7.
- `js/app.js`: simulator UI and the "How it works" pictures. `js/results.js`, `data/results.js`: the letter's figure data. `js/hero3d.js`: the 3D cover (three.js r149, MIT).
- `assets/`: the simulation code. `paper.html`: placeholder until the paper is posted.

Static files only, no build step.
