# DFT AGENT

![DFT Agent](docs/assets/dft-agent-banner.png)

**[Download for Mac](https://github.com/cuiqirui99/DFT-AGENT/releases/download/v0.5.1/DFT-Agent-0.5.1-macOS-arm64.dmg)** · **[Windows beta](https://github.com/cuiqirui99/DFT-AGENT/releases/download/v0.5.1/DFT-Agent-0.5.1-Windows-x64-beta.exe)** · v0.5.1 · [Getting started](docs/quickstart.md) · [中文](README.zh-CN.md)

Build materials, run calculations and explore the results in conversation. DFT Agent connects your AI account to your computing cluster, with structures, tasks and results kept together in a project.

VASP · Quantum ESPRESSO · ABINIT · CP2K · Elk · SIESTA · LAMMPS · RSPt · UppASD

[Qirui Cui](https://www.kth.se/profile/qiruic?l=en), KTH Royal Institute of Technology. With the support from [Anna Delin](https://www.kth.se/profile/annadel).

## Work in a project

Keep a separate workspace for each study. Return to an earlier conversation, revise a task, inspect its files, or start another calculation from the same structure. A workflow can use different methods and engines at different stages.

![DFT Agent project with a conversation and structure viewer](docs/assets/workspace-0.4.9.png)

*A 192-atom MoS₂ sheet, built in conversation and edited with a Se substitution.*

## Build and edit materials

Upload a CIF or POSCAR, find a published structure, or build one in chat. Create crystals, surfaces, interfaces, nanoribbons, magnetic junctions, layered and twisted structures, MOFs and COFs.

Change elements, remove atoms, enlarge the cell, apply strain or adjust layer spacing. Inspect atoms and bonds in 3D, keep earlier versions, and use the saved structure directly in a calculation.

[Structure tools](docs/structures.md) · [Point defects](docs/defects.md)

## From jobs to results

Refine calculation parameters and cluster resources in the conversation. Review the prepared inputs, confirm submission, and follow the job. Continue from compatible completed stages or supported MD checkpoints while keeping earlier runs.

Ask about the results, compare runs, change a plot, or request a report. Download retained engine outputs, CSV/JSON tables, HTML reports and PNG/PDF/SVG figures from the project.

![SrTiO3 band structure and element-resolved density of states](docs/assets/srtio3-results.png)

*SrTiO₃: band structure and element-resolved DOS from a VASP calculation.*

![Aluminium phonon dispersion and electron–phonon coupling spectrum](docs/assets/al-electron-phonon-results.png)

*Aluminium: phonon dispersion and electron–phonon coupling from Quantum ESPRESSO calculations.*

## Calculations

| Area | Workflows |
| --- | --- |
| Electronic structure | Relaxation, SCF, bands, DOS, magnetism, SOC, DFT+U and hybrid functionals. |
| Defects | Vacancies, substitutions and interstitials; charge states, defect levels and supported charged-cell corrections. |
| Lattice and superconductivity | Phonons, NEB, electron–phonon coupling and conventional superconductivity. |
| Molecular dynamics | First-principles MD, selected LAMMPS potentials, trajectories, thermodynamic data, RDF and MSD. |
| Magnetism | RSPt SCF, bands, DOS, exchange tensors and anisotropy with your existing installation; UppASD spin dynamics, Monte Carlo sampling and magnon spectra. |

Available methods depend on the engine. [VASP and methods](docs/methods.md) · [Quantum ESPRESSO](docs/qe.md) · [ABINIT, CP2K and Elk](docs/open-source-codes.md) · [SIESTA](docs/siesta.md) · [Molecular dynamics](docs/molecular-dynamics.md) · [RSPt](docs/rspt.md) · [UppASD](docs/uppasd.md)

## Start here

**Mac stable** supports Apple Silicon Macs with macOS 14 or later. Open the `.dmg`, drag **DFT Agent** to Applications, and launch it. For **Windows x64 beta**, run the `.exe` installer and open DFT Agent from the Start menu. [Windows beta setup](docs/windows.md).

Both include Python and the scientific libraries. Create your first project, then:

1. **Connect AI.** Sign in with Codex CLI or Claude Code CLI, or enter an API key in **Connections → Model**. [Accounts and tokens](docs/models.md).
2. **Connect your cluster.** Enter its SSH address and follow the password or verification-code prompts. After the sign-in the app probes the cluster read-only, and the connected model judges its scheduler and software from that output. The app then submits a short test job for VASP, Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA, LAMMPS and UppASD, and checks Python, Wannier90 and RSPt on the login node. Missing open-source programs are offered for installation. [Cluster setup](docs/install.md#your-first-cluster-setup).
3. **Start a calculation.** Upload or build a structure, describe the calculation, and refine the plan. Review its inputs and resources before submitting.

You can also register a cluster from the terminal in one command:

```text
dft-agent setup "My cluster" --host login.example.org --user alice --provider codex --install-missing --require vasp python
```

Replace the host and username. Setup finds a work folder, software environments and existing POTCAR libraries; `--workdir` is optional. Explicit or saved work folders take priority. Add `--workdir /scratch/alice/dft-agent` when registering to choose a folder yourself. For a saved connection, omit `--host` and `--user`. The example uses your signed-in Codex CLI and needs no desktop clicks. Setup checks all supported programs and may submit small jobs. `--require vasp python` sets which checks must pass for the command to succeed. Without `--provider`, setup uses a connected model or the built-in detection rules. Use `--status` to read saved results or `--vasp /path/to/vasp_std` to select your own executable. [Mac and Windows CLI launchers and setup options](docs/install.md#command-line).

Use `prepare --cluster "My cluster"` to reuse the verified environment. VASP `task --cluster` and `prepare --cluster` can also use an existing installation that matches the saved detection and configuration; this does not mark it verified or change `--require`. PAW libraries are discovered automatically, with manual paths still supported, and submission checks the full set needed by the structure. See the [VASP and Python examples](docs/examples.md).

Model calls use your own account and quota; calculations use your cluster allocation. VASP and RSPt use your existing installations; VASP also needs your licensed potentials. Detected VASP is checked without a separate license confirmation. Failed automatic choices can fall back to other detected VASP installations; an explicitly selected VASP stays selected. Codex CLI and Claude Code CLI can use project tools across several steps; API connections work one step at a time.

[Installation help](docs/install.md) · [Project guide](docs/quickstart.md) · [Scientific guidance](docs/harness.md) · [Memory](docs/memory.md) · [Report an issue](https://github.com/cuiqirui99/DFT-AGENT/issues)

<details>
<summary>Workflow</summary>

![DFT Agent workflow](docs/assets/workflow.png)

</details>

Free for personal, academic and commercial use. This release distributes the application without its source tree. [License](LICENSE) · [Previous versions](https://github.com/cuiqirui99/DFT-AGENT/releases).

## Citation

Cui, Q. (2026). *DFT Agent* (Version 0.5.1). [GitHub release](https://github.com/cuiqirui99/DFT-AGENT/releases/tag/v0.5.1) · [Zenodo archive](https://doi.org/10.5281/zenodo.25540169).

[Release notes](CHANGELOG.md) · [Notices](NOTICE.md)
