# NASA JSC iMETRO Asset Provenance

- **Upstream Repository:** `https://github.com/NASA-JSC-Robotics/clr_ws`
- **Pinned Commit SHA:** `2623bf02e0c619d5fa76649a984a532b8fcab95a`
- **Upstream Path:** `src/clr_demos/clr_connector_mating_demo/`
- **License:** Apache License 2.0 (see `LICENSE` in this directory)
- **Attribution:** NASA Johnson Space Center, Dexterous Robotics Team (iMETRO / ChonkUR L. Rail-E).

## What Is Unmodified NASA JSC Geometry vs. LunArmBench Overlay

| Component | Origin | Classification |
| --- | --- | --- |
| ChonkUR L. Rail-E (Vention 2.0 m rail, Ewellix 700 mm lift, UR10e, Robotiq Hand-E w/ DextIVR v6 fingers, wrist F/T, RealSense cameras) | NASA JSC `clr_ws@2623bf02` | Public NASA open-source asset |
| iMETRO habitat environment (EXPRESS rack, MERLIN door, Task Trainer, Hatch 4060, CTB) | NASA JSC `clr_ws@2623bf02` | Public NASA open-source asset |
| Connector receptacle (`50.8 mm` ID × `109.5 mm` bore, 39 convex collision meshes) & chamfered peg (`44 mm` OD, `5 mm` 45° chamfer) | NASA JSC `clr_ws@2623bf02` | Public NASA open-source asset |
| Free-body dynamic connector plug with releaseable grasp, contact-pin spring/back-out force, mechanical latch detent, cable drag | LunArmBench V0 overlay | Benchmark-defined evaluation layer |
| Optional passive alignment funnel collar (hardware comparator) | LunArmBench V0 overlay | Benchmark-defined hardware comparator |
| Independent fixture truth sensors (depth, latch switch, post-release retention hold, `24 V / 48 W` test load + injectable upstream supply fault) | LunArmBench V0 overlay | Benchmark-defined independent oracle |

> **Scope & Honesty Notice:** This demo does **not** claim to use unpublished NASA DSpARC Mission B cryogenic/power coupler CAD, NASA endorsement, or flight qualification. It reuses NASA JSC's published Apache-2.0 iMETRO simulation assets and adds an independently scored post-release verification layer designed so future official Mission B fixtures can be swapped in cleanly.
