# Oblivion Remastered Performance Fix — Extra Engine Optimizations (Beta Fork)

[![Build](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/actions/workflows/build.yml/badge.svg)](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/actions/workflows/build.yml)
[![Latest release](https://img.shields.io/github/v/release/viktor2097/OblivionRemasteredPerformanceFix?include_prereleases)](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/releases)

> **Built on [OblivionRemasteredPerformanceFix 2.0.2](https://github.com/LTSharpe/OblivionRemasteredPerformanceFix) by [LTSharpe](https://github.com/LTSharpe).**
> All core foundations, reverse-engineering framework, benchmark kit, and 40+ base fixes come from LTSharpe's upstream project. If you enjoy a smoother game, please support the original mod on **[Nexus Mods](https://www.nexusmods.com/oblivionremastered/mods/5709)** or **[GitHub Sponsors](https://github.com/sponsors/LTSharpe)**.
>
> This fork exists to beta-test additional UE 5.3 engine optimizations, loading/door speedups, and an optional distant-LOD pop-in fix across broader hardware, with the goal of upstreaming clean, verified engine fixes back into LTSharpe's main repository.

**[Download Beta from GitHub Releases](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/releases)** ·
**[Upstream Project (LTSharpe)](https://github.com/LTSharpe/OblivionRemasteredPerformanceFix)**

---

## Benchmark Results

Measured at **4K (3840×2160) · All Max (Ultra) · Hardware Lumen · DLSS Performance · RTX 5090 + Ryzen 7 9800X3D**, with clean Steam restarts per pass, PresentMon-only capture (no video recording overhead), and `HlodGapFill=1` active on all open-world Extra passes.

### Gameplay & Stress Routes (2x Frame Gen)

![Summary — 2x Frame Gen](docs/images/02_summary_2x_fg.png)

| Route | Build | Avg FPS | 1% Low | 0.1% Low | Max Frame | P99 Jitter | Hitches ≥ 20 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **Weye Horse Ride (63s)** | Base Game | 142.2 | 59.3 | 37.1 | 50.3 ms | 12.81 ms | 25 |
| | PerfFix 2.0.2 | 161.4 | 119.7 | 88.8 | 15.9 ms | 3.23 ms | 0 |
| | **2.0.2 + Extra** | **169.5** | **134.7** | **109.9** | **11.6 ms** | **1.93 ms** | **0** |
| **Imperial City Flight (22s)** | Base Game | 135.0 | 45.5 | 26.6 | 48.7 ms | 19.53 ms | 38 |
| | PerfFix 2.0.2 | 161.1 | 94.5 | 76.9 | 15.8 ms | 5.73 ms | 0 |
| | **2.0.2 + Extra** | **171.4** | **130.4** | **92.4** | **12.2 ms** | **2.66 ms** | **0** |
| **IC Market District Walk (30s)** | Base Game | 145.1 | 71.1 | 50.9 | 21.0 ms | 10.03 ms | 4 |
| | PerfFix 2.0.2 | 163.9 | 92.6 | 73.6 | 16.8 ms | 5.90 ms | 0 |
| | **2.0.2 + Extra** | **170.5** | **120.7** | **99.4** | **11.7 ms** | **3.56 ms** | **0** |
| **Tamriel 300 m/s Stress (68s)** | Base Game | 92.2 | 21.9 | 12.4 | 461.6 ms | 44.93 ms | 603 |
| | PerfFix 2.0.2 | 137.9 | 61.3 | 35.5 | 70.2 ms | 12.79 ms | 37 |
| | **2.0.2 + Extra** | **164.0** | **94.6** | **67.2** | **18.6 ms** | **6.95 ms** | **0** |
| **Shivering Isles 200 m/s Stress (37s)** | Base Game | 78.5 | 19.5 | 12.2 | 115.5 ms | 45.24 ms | 348 |
| | PerfFix 2.0.2 | 141.0 | 59.5 | 28.0 | 87.6 ms | 15.17 ms | 30 |
| | **2.0.2 + Extra** | **162.1** | **91.0** | **63.7** | **21.9 ms** | **7.66 ms** | **2** |

![Frame Times — 2x Frame Gen](docs/images/04_frametimes_2x_fg.png)

### Save Load & Door Transitions (No Frame Gen)

![Save Load & Door Transitions](docs/images/05_loading_and_doors.png)

| Transition | Base Game | PerfFix 2.0.2 | **2.0.2 + Extra** | vs Base | vs 2.0.2 |
|---|---:|---:|---:|---:|---:|
| Cold Save Load (Menu → IC Market) | 8.81 s | 7.69 s | **4.32 s** | -51% | -44% |
| Early Doors (2 doors, during startup PSO) | 18.57 s | 15.76 s | **3.91 s** | -79% | -75% |
| Steady-State Doors (4 doors, post-PSO) | 13.58 s | 9.62 s | **6.60 s** | -51% | -31% |
| **Total All 7 Transitions** | **40.96 s** | **33.08 s** | **14.82 s** | **-64% (-26.1 s)** | **-55% (-18.3 s)** |

> **Hardware note:** These results are from a high-end NVIDIA/X3D test rig. Gains on other CPUs and GPUs (especially AMD, Intel, 6-core CPUs, and 8–16 GB VRAM cards) will vary — tester reports from different setups are very welcome!

---

## What’s Added on Top of PerfFix 2.0.2

### 1. Frame-Pacing, Rendering & CPU Optimizations (Same Graphics)
- **D3D12 OS Shader Cache (`D3dShaderCacheNoCompress`, `D3dShaderCacheAsyncFlush`)**: Stops Windows' `D3DSCache.dll` from enabling NTFS LZNT1 compression on `.dxcache` SQLite databases and moves main-database `FlushFileBuffers` off the exclusive cache lock, eliminating 60–90 ms shader-cache WAL checkpoint stalls.
- **PSO Wait Spin Fix (`PsoWaitNoSpin`)**: Replaces UE 5.3's busy-spin on `QueryPerformanceCounter` inside `FD3D12PipelineState::InternalGetPipelineState` with `WaitOnAddress` + TaskGraph reserve-worker handoff, preventing worker starvation.
- **Ray Tracing, RVT, Lumen & Virtual Texture Fast Paths**: Zero-UB SBT caching, direct SBT upload, L2-resident RT hit-group cache, RT PSO cache eviction disable, parallel VT gather & fast page lookup, RVT landscape clip & primitive transform dedup, faster Lumen primitive add/remove, and Nanite/RT improvements.
- **Streaming Upload Pools, TLAS & Instance Buffers (`GpuPoolSpareUploadStream`)**: Quiet-scheduled streaming overflow upload spares + loading-screen pre-warm ladder (VRAM-budget gated), +25% geometric RT `SceneBuffer` growth, and higher `InstanceSceneData` floor on 24+ GB GPUs.
- **Garbage Collection & Local Map Purge (`LocalMapDestroyBatch`)**: Batches `ULocalMapComponent::BeginDestroy` from O(N×M) repeated capture-list scans down to O(N+M), eliminating 30–50 ms GC purge spikes.
- **Physics, NPCs, Streaming & Core Overhead**: AVX2 Chaos overlap/sweep/raycast queries, Chaos push-keep & physics pre-drain, fast water quadtree, fast ISM transform builder, `EndPlay` delegate & `StateCond` caches, `ControlRig` init & `PairingSync` fast paths, `FMallocBinned2` TLS thread caches & unlock path, faster navmesh link/layer detach, and stat-gated in-memory INI parsing (eliminating ~80 ms/s of `MonitorThread` config polling).

### 2. Loading & Door Transition Improvements
- **Faster cell loading & door transitions**: `LoadFast` patches, first-bind PSO warmup, async-work wait improvements, VT file cache / locked IO priority, and IO cell flush optimizations.

### 3. Optional Distant LOD Pop-In Fix (`HlodGapFill=1`)

![HlodGapFill Before vs After — Lake Rumare & Kvatch Ayleid Ruins](docs/images/hlod_gap_fill_before_after.jpg)

- **What it fixes:** UE5's World Partition only loads full gameplay cells (`MainGrid`) out to 128 m and relies on `HLOD0` out to 768 m, but thousands of exterior meshes (buildings, ruins, arches, bridges, glowing rune stones, obelisks, docks, fences, boardwalks, cliffs) were never baked into `HLOD0` — causing them to pop into existence at 128 m.
- **How it works:** On first visit to any World Partition map (Cyrodiil, Shivering Isles, or modded maps), a low-priority background thread reads cooked `.utoc`/`.ucas` packages directly using the game's own Oodle decompressor, diffs missing solid geometry against existing HLODs (filtering out foliage, alpha cards, clutter, and quest-dependent/destructible actors), and saves a small per-map cache (`OblivionPerfFix-hlodgap-<Map>.bin`, ~16 ms reload thereafter). At runtime, it attaches lightweight, collision-free, non-ticking Instanced Static Meshes (`768 m` for landmarks, `320 m` shadow-free for clean smaller details) that hide automatically the exact frame the real 128 m cell loads in — zero extra ticking actors, zero z-fighting, and near-zero measured FPS impact.
- **Optional:** Set `HlodGapFill=0` in `OblivionPerfFix.ini` (and restart) to install zero hooks and leave vanilla LODs completely untouched.

---

## Install (Two Minutes)

1. Download `OblivionPerfFix-<version>.zip` from **[Releases](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/releases)**.
2. Extract into your `Oblivion Remastered` game folder so `version.dll` and `OblivionPerfFix.ini` land in `OblivionRemastered\Binaries\Win64\`.
   - *Xbox / PC Game Pass:* place `version.dll` and `OblivionPerfFix.ini` in `OblivionRemastered\Binaries\WinGDK\`.
   - *OBSE64 / another `version.dll` mod:* rename `version.dll` to `OblivionPerfFix.dll` and place both files in `OblivionRemastered\Binaries\Win64\OBSE\Plugins\`.
   - *Linux / Steam Deck:* add `WINEDLLOVERRIDES="version=n,b" %command%` to Steam launch options.
3. Launch the game and verify `OblivionPerfFix.log` is created next to the DLL.

**To uninstall:** Delete `version.dll`, `OblivionPerfFix.ini`, and any `OblivionPerfFix-hlodgap-*.bin` cache files. Your saves never depend on this mod.

---

## Beta Testing & Bug Reports

This is a **beta build** — testing reports from **AMD Radeon**, **Intel Arc**, **8–16 GB VRAM GPUs**, **6-core CPUs**, **Game Pass**, and **Linux/Proton** are especially valuable.

If you hit a crash, visual artifact, ghost object, or stutter:
1. Open an issue on **[this fork's Issues page](https://github.com/viktor2097/OblivionRemasteredPerformanceFix/issues)** (please don't report beta-fork bugs to LTSharpe's upstream tracker!).
2. Attach `OblivionPerfFix.log` (and `OblivionPerfFix-crash.txt` if it crashed), plus your CPU/GPU, resolution, and settings.
3. To check whether a visual or gameplay quirk comes from the LOD gap filler, set `HlodGapFill=0` in `OblivionPerfFix.ini`.

---

## Safety, Credits & Licence

- **In-memory only:** No game files or saves are modified. If a future game patch changes an engine function, affected fixes switch themselves off safely and log it.
- **Transparent builds:** Releases are compiled directly from source via GitHub Actions on clean Windows runners with build provenance attestation.
- **Workflow & Credits:** Fork optimizations, Kernel ETW profiling, reverse engineering, and verification were directed by [viktor2097](https://github.com/viktor2097) using AI-assisted coding and auditing. Built on [LTSharpe/OblivionRemasteredPerformanceFix](https://github.com/LTSharpe/OblivionRemasteredPerformanceFix) (MIT License, Copyright © 2026 LTSharpe and contributors: Mishu117, mkusm, cgisquet, bpodwinski, luisAzcuaga). Not affiliated with Bethesda Softworks, ZeniMax, Virtuos, Epic Games, NVIDIA, or AMD.
