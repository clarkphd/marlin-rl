# MARLIN: project specification

MARLIN (Marine Acoustic Reinforcement Learning INterface) simulates
platforms that sense, communicate and navigate in a physically modelled
ocean, for single- and multi-agent reinforcement learning. The aim is a
common interface for multi-platform acoustic simulation, and later
magnetic simulation.

## How to read the specs

Each capability has one file under `specs/`. A requirement states what
the system SHALL do; each scenario is a check in GIVEN / WHEN / THEN
form. Every requirement carries a status:

- **Built**: implemented, with the named test in `tests/`.
- **Built, untested**: implemented, no automated test yet.
- **Planned**: not implemented.

A requirement moves to Built only when its scenario is an automated
test. Change a spec in the same commit as the code it describes.

## Capabilities

| Capability | Spec | State |
|---|---|---|
| World simulation | `specs/world-simulation` | Built |
| Scenario configuration and parts registry | `specs/scenario-configuration` | Built |
| Ocean and atmosphere | `specs/ocean-environment` | Built (idealised, gridded site); reanalysis fields planned |
| Data ingestion | `specs/data-ingestion` | Built; providers planned |
| Propagation loss | `specs/propagation-loss` | Built (spherical, geometric, RAM) |
| Passive sonar, noise and detection | `specs/passive-acoustics` | Built |
| Platforms and vehicle dynamics | `specs/platforms` | Built |
| Navigation | `specs/navigation` | Built |
| Communications | `specs/communications` | Built |
| Localisation | `specs/localisation` | Built (received level); bearings and time differences planned |
| Tasks and learning interfaces | `specs/tasks-and-interfaces` | Built (search, localise) |
| Training | `specs/training` | Multi-agent PPO built; single-agent runner and curriculum planned |
| Policy assessment | `specs/policy-assessment` | Planned |
| Thesis reproduction | `specs/thesis-reproduction` | Parity tests built; pipelines planned |
| Active sonar | `specs/active-sonar` | Planned |
| External platforms (ROS 2) | `specs/ros-bridge` | Planned |
| Magnetics | `specs/magnetics` | Planned |
| Build, test and release | `specs/build-and-test` | Built |

## Conventions

- Local frame: x east, y north, z depth positive down, metres. Air is
  negative z. Headings are radians anticlockwise from east.
- Levels are dB re 1 uPa at 1 m (sources), dB re 1 uPa2/Hz (noise
  spectra) and dB re 1 m (loss).
- Python 3.10 to 3.13. Code passes black, ruff and strict mypy.
