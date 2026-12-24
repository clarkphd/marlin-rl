# What is built in version 4

Version 4 is in alpha: names and defaults can still change between releases.

| Area | State |
|---|---|
| Multi-platform world, PettingZoo and Gymnasium interfaces | built, tested |
| Spherical spreading; RAM parabolic equation (per path, or one field for a range-independent ocean) | built, tested against MARLIN3 |
| Wavenumber integration; loss averaged over a modem's band for a range-independent ocean | built, tested against the parabolic equation |
| Passive sonar, detectors, Wenz and map-driven ambient noise, Thorp absorption | built, tested |
| Vehicle dynamics (ideal, kinematic, glider, drifter), currents, wind shear | built, tested |
| Navigation error (compass, speed log, unmeasured current, bottom lock, satellite fixes) | built, tested |
| Acoustic communications (link budget, fading, bit errors, error correction, delay, collisions, keys, one-way modems, relaying) | built, tested |
| Particle tracker; localisation task | built, tested |
| Data layers from NetCDF, Zarr and CSV | built; file readers not yet tested in CI |
| Real-ocean sites (reanalysis, GEBCO, sediment database) | not yet ported |
| Multi-agent PPO trainer; infotaxis and other baselines; scoring on the same episodes | built, tested |
| Figures and training of the papers and the thesis | in [papers/](../papers/README.md), on the versions that produced them |
| Curriculum training in this version | not yet ported; runs from `papers/curriculum` |
| Active sonar, ROS 2 bridge, magnetics | not yet built |
