# Changelog

## 0.5.1 — 2026-12-22

- Run `setup` from the command line to register a new cluster or use a saved connection and check its programs. Use `--provider codex --install-missing` with a signed-in Codex CLI to configure software without desktop clicks. Without `--provider`, setup uses a connected model or the built-in rules. With `--save-password`, the terminal prompts for the SSH password and saves it in the system credential store. Python selection now tests NumPy linear algebra and prefers environments with SciPy. Use `--install-missing` to allow a separate environment or `--no-install-missing` to disable automatic installation.
- Make `--workdir` optional for a new CLI connection. Preserve explicit and saved folders; otherwise check personal writable locations and storage quotas, prefer existing workspaces, and use anonymous candidate details with a connected model when needed. Try `$HOME/dft-agent` last; manual selection remains available.
- Find existing installations even when their build records are long or nested under another work folder. When the model retries a failed program, keep the launch settings of programs that already passed.
- Resume interrupted setup checks and installations with the same software options and existing jobs. Different software settings are rejected while setup is unfinished.
- Reuse a verified environment with `prepare --cluster`. VASP `task --cluster` and `prepare --cluster` can also use a detected installation matching the saved configuration, without marking it verified or changing `--require`. Prepare a Python script with `--task python` and name the output files to collect with `--output`.
- Test an existing VASP installation with the cluster’s POTCARs. The silicon check needs the selected Si potential; real materials are checked against their own required POTCAR labels. If an automatically selected build fails its test, try other existing builds and remember the one that works. An explicit VASP path stays selected.
- Find existing PAW libraries, including those without Si, through environment variables, VASP modules and user or site directories. Check every potential required by the structure before submission. Only the first stage with an automatically selected PBE library may switch to another detected PBE library containing the full set; keep that choice for later stages. Preserve explicit paths, never mix or download POTCARs, and require no separate license file or confirmation.
- Reuse installed library files that match the catalog. If MPI fails to start during an automatic Slurm check, test the same program with `mpirun` before selecting it.
- Keep the requested Quantum ESPRESSO grid and cutoffs when adding a DOS or projected DOS stage. Changing the number of empty bands alone reuses the SCF density.
- Use the same model CLI selection in the terminal and desktop when multiple versions are installed.
- Allow more time to load prerequisites for hidden modules such as SIESTA. A timeout alone no longer triggers a new installation.
- Use SFTP for compatible Paracloud transfers on macOS, with a fallback for older servers.
- Resume result collection after a connection failure even if the scheduler has since cleared its accounting record. VASP, Quantum ESPRESSO and the other engine workflows retain the confirmed final job state and recover the original results.
- Reject a Wannier90 software check that times out or is terminated after printing its version.
- Reject an invalid final RSPt energy, Fermi level or density residual instead of accepting an earlier valid value. Check both self-energy residuals when RSPt reports separate Matsubara and real-axis values.
- Write the RSPt exchange, DFT+U and DMFT helper scripts as UTF-8 with Linux line endings on Windows.
- Show the RSPt input review's actual stage parameters and job resources, and fix the model menu popover.
- Provide a Windows x64 beta installer alongside the stable macOS Apple Silicon app, with installation and RSPt workflow instructions.

[Validation](docs/validation-0.5.1.md).

## 0.5.0 — 2026-11-10

- Set up cluster software automatically after a sign-in. The app probes the cluster read-only: scheduler commands and their versions, partitions, the module listing, compilers, MPI, glibc and storage. From that raw output a connected model judges the scheduler (Slurm, PBS, LSF or SGE), the partition and account, and one entry per program: its module, load commands and version command, or an installation route. The code checks the judgement and runs its load commands, and the version command where a program has one, on the login node. It then submits a short test job for VASP, Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA, LAMMPS and UppASD and reads its state, and checks Python, Wannier90 and RSPt on the login node. Only a passed check marks a program verified. What fails goes back to the model with its output, a bounded number of times, and the first finished test job confirms the scheduler. Jobs are submitted with the app's own Slurm or PBS commands; the command templates in the judgement are checked and stored, not run. The automatic setup starts only within an hour of a sign-in or a successful connection test; for a cluster saved by an earlier version, Connections → Software asks the user to press Test connection first.
- With a connected model, decide nothing about a site in the code: a Slurm cluster that ships PBS-style wrappers (qsub, qstat, qdel beside sbatch), such as Paracloud, is settled by the model's judgement and the test job, not by a folder rule. Without a model, or when the model does not answer, the built-in detection rules are used and Connections says so; on a Slurm cluster with PBS-style wrappers, choose Slurm in the cluster settings. A later check without the model keeps the environments that a judgement set up. A cluster that the built-in rules set up, because no model was connected or the model did not answer, is checked again with the model once, after a model connection test has succeeded since that setup finished. Installing a program or turning on automatic installation afterwards does not repeat this check. Like every automatic setup, it starts only within an hour of a sign-in or a successful connection test of the cluster. A scheduler this version cannot submit to (LSF, SGE) is reported as such.
- Ask before installing: missing or broken open-source programs (Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA, LAMMPS, UppASD) are offered one by one with an Install button; automatic installation is a setting the user turns on. Automatic installations need a storage quota that was actually read (Lustre, NFS, XFS, ext, GPFS and BeeGFS; the GPFS and BeeGFS readers were checked against sample output only) and keep a reserve. A failed installation is not started again automatically for a week unless its inputs change. Pressing Install skips that wait and also works when no quota limit could be read, using the file system's free space; it stops when the space read is too small or no free space could be read.
- Keep what was verified on each cluster as experience the model reads at the next check (for example after a sign-in once a day has passed, or with Check again), with notes about the cluster the user can edit in Connections.
- Show the setup's progress and outcome per program in Connections, in the interface language; agents read the same status, and new calculations use the verified environment automatically. Test jobs stage their own input files, never touch the user's library folders, and detect when a known MPI launcher (such as srun, mpirun or mpiexec) starts separate one-rank copies of an MPI program instead of one MPI job.
- Plan, revise and run RSPt SCF, bands and total DOS from chat using an existing installation.
- Support collinear magnetic configurations and SOC along a common spin axis.
- Keep ground-state settings when revising spectra, verify both energy and density convergence, and reuse the accepted SCF state within a workflow.
- Return native outputs, numerical tables and plots for review and follow-up analysis.
- Install UppASD and use RSPt exchange data for spin dynamics, temperature scans, spin relaxation and magnon spectra.
- Run full UppASD input decks, retain complete spin states between tasks, and revise calculations and plots in chat.
- Keep the other projects, Connections and Settings reachable when a project's folder was moved or deleted outside the app; the page names the problem instead of stopping the sidebar. Releases since 0.4.4 had the same problem.
- Name runs under Attach results by their step and start time, as in the side panel; earlier versions showed their folder IDs there.
- Fix the app for macOS 14: the bundled orjson library was built for macOS 15 and later, so the app's pages could fail to load there. Earlier Mac releases had the same problem. Every bundled library now declares macOS 14 or earlier.

This release provides the macOS Apple Silicon app and documentation. The application source tree is not published. No new Windows installer is included. Earlier releases and their licenses remain unchanged.

[Validation](docs/validation-0.5.0.md).

## 0.4.10 — 2026-11-05 (not published on its own; its fixes are part of 0.5.0)

- Fix Claude Code CLI connections on macOS: the CLI now receives the user name it needs to read its keychain sign-in, so connection tests and agent conversations no longer fail with a generic error after a successful sign-in check.
- Check Claude Code and Codex sign-ins in the same environment as their requests, and give both CLIs the proxy, certificate and Windows or Linux sign-in settings they need.
- Name the cause when a CLI request fails (an expired or invalid sign-in, a usage, credit or quota limit, a region block, a request that is too long, a network, proxy or certificate problem, or missing Git Bash on Windows), in the interface language, instead of a generic failure.
- Reply in the language the user writes in, and in the interface language when a message shows none, for example a single word such as "build". Explanations of verified results stay in English, because their checks read English text.
- Keep the conversation to the answer: the raw tool-call list and structure record are gone, structure warnings and sources read as short notes, and every saved file a reply names can be downloaded.
- Show structure, input-review, cluster-setup and search notes in Chinese when the interface is in Chinese.
- Return large structures to the agent in a compact form, so Claude Code no longer drops the result and stores it outside the app.
- Import 2D database entries such as JARVIS monolayers as sheets, so they can be rolled into nanotubes directly.
- Open faster: the app keeps its font cache instead of rebuilding it at every start (about 10 s).
- Polish the interface: your own messages on the right, files as compact chips, a clearer search field, the logo shown again, and the first-start page, new-project page and settings at a readable width.
- Name saved structures by what they are, such as "CrI3 · 112 atoms · twisted bilayer", in replies, downloads, structure cards, file lists and build forms, and runs in the side panel by their step and start time; internal folder IDs and paths no longer appear there. The agent also does what its tools allow before asking you.
- Treat Slurm's PBS-style commands (qsub, qstat and qdel next to sbatch) as Slurm, also for clusters tested before, so software detection is no longer refused with "choose Slurm or PBS" on clusters such as Paracloud. Superseded in 0.5.0 by the model's judgement and a test job; without a connected model, choose Slurm in the cluster settings.
- Keep your place: the open conversation is highlighted in the sidebar, and Connections and Settings lead back to it.
- Scrolling over a 3D structure moves the page; hold ⌘ or Ctrl while scrolling, or pinch, to zoom.
- Show the conversation header's controls in full ("Step by step" and the model name were cut off); narrow windows wrap them.
- Stop the app's background server when the app is quit from its menu or with ⌘Q; it used to keep running unseen.
- Keep the side panel to what matters: your structures, and your calculations with their steps, results and, folded away, the programs' output; it stays in view and scrolls on its own. The raw file browser, raw records and the panel-size control are gone, and the input review shows the input files with a short table of each stage's settings and one line of resources instead of raw records.

[Validation](docs/validation-0.4.10.md).

## 0.4.9 — 2026-11-01

- Build and revise complex structures in conversation, then prepare calculations from them.
- Work with point defects, charge states and SIESTA calculations.
- Inspect MD trajectories and thermodynamic results; continue supported calculations from verified checkpoints.
- Revise task parameters and computing resources without overwriting previous attempts.
- Create reports, tables and plots from recorded results.
- Fix connection recovery, model switching and continuation details shown during input review.

This release provides the macOS Apple Silicon app and documentation. The application source tree is not published. Windows end-to-end acceptance is still pending, so no new Windows installer is included. Earlier releases and their licenses remain unchanged.

[Validation](docs/validation-0.4.9.md).

## 0.4.8 — 2026-10-26

- Resume interrupted project runs and continue their remaining approved stages.
- Revise workflows in Automatic mode before preparing inputs, including steps waiting for earlier results.
- Fix environment selection and replanning after a software environment changes.
- Preserve conversation requirements and saved step goals when planning inputs.
- Fix QE repair parameters, installation retries and resource review.
- Keep site resource options during installation and fix OpenPBS setup.
- Update setup guides, download links and the workflow diagram, and fix PyPI documentation and image links.

## 0.4.7 — 2026-10-26

- Use orange accents and align interface colors with the selected light or dark theme.

## 0.4.6 — 2026-10-23

- Install and sign in to Codex CLI or Claude Code from Connections, with automatic status checks and clear failure messages.
- Guide API setup with provider links, region detection, model discovery and a real connection test.
- Detect local model servers and keep support for custom ports.
- Fix model selection, failed credential saves and connection error messages.

## 0.4.5 — 2026-10-23

- Read calculation outputs and saved metadata as UTF-8 on Windows, preserving Unicode labels and paths.
- Add ABINIT 10, CP2K 2026 and Elk 10 for relaxation, SCF, bands and DOS, with spin, spin–orbit coupling and DFT+U where each code supports them. Plan them in chat and combine them with VASP and QE steps.
- Install these codes from **Connections** without compiling: the app picks pinned conda-forge packages for the cluster's architecture and glibc, checks every hash, and verifies the installation with a silicon calculation. Each package set is checked for the glibc symbols and shared libraries its programs actually load, a failed installation can be planned again without rebuilding its environment, and installer downloads are removed once the test passes.
- Detect site installations of ABINIT, CP2K and Elk. Install pinned PseudoDojo pseudopotentials, CP2K basis sets and Elk species per element.
- Check library files, inputs, checkpoints and outputs by hash before results are accepted or explained. A program that writes a complete output but crashes while exiting is not accepted; the step quotes the crash from the job's error log.
- Upgrade older workspaces automatically to record the new codes.
- Fix a race in which two app processes sharing a workspace could mark a running job as needing attention.
- Keep a relaxed crystal's band path: paths for VASP, QE and the new codes use a 0.02 Å symmetry tolerance, and every path segment gets at least 10 k-points. A relaxed silicon cell had shown monoclinic labels, and the bundled silicon sample drew its bands as straight lines.
- Recompute the silicon sample with VASP: a PBE cell relaxation, a 16×16×16 mesh, the Γ–X–U|K–Γ–L–W–X path at 60 points per Å⁻¹ and a tetrahedron DOS.
- Draw relaxation energies on whole ionic steps, also when a relaxation converges after one step; QE relaxation plots now mark each step.
- Say when VASP stops because it finds no licence file, instead of reporting a missing vasprun.xml.
- Draw QE, ABINIT, CP2K and Elk band structures and DOS like the VASP ones: an 8 eV window on either side that stops where the computed bands end, spin up and down with a legend, joined labels at path jumps (A|L, which QE had shown as L) and subscripts (H₂ instead of H_2). Insulators start at their valence band maximum. Earlier plots included every semicore band down to −120 eV.
- Give monolayer band paths only their in-plane segments, antiferromagnets the path of their magnetic cell, and spin–orbit runs without a magnetic moment the time-reversal path: GaAs and MoS2 had repeated theirs with primed points.
- Add empty bands to QE band, NSCF and DOS stages, and a few to insulator SCF runs, which now report a gap. QE band plots and DOS of insulators had shown no conduction bands. The count uses each UPF's valence, now recorded at installation and listed for the bundled libraries.
- Converge QE band and NSCF eigenvalues to 1e-6 Ry, about 1e-5 eV. pw.x's default of about 1e-11 Ry stalled or stopped the diagonalization for GaAs, Fe and CrI3.
- Add spin–orbit coupling to QE with the fully relativistic PseudoDojo UPFs (`--library pseudodojo-fr`), pinned per file.
- Run spin-polarized QE insulators with a narrow Gaussian smearing; pw.x stops on fixed occupations with two spins unless the total moment is fixed.
- Compute QE DOS with optimized tetrahedra on three-dimensional meshes and a 0.14 eV Gaussian on layers; dos.x had kept an insulator's unbroadened occupations, which gave a spiky DOS. Run dos.x on one MPI rank, which on many ranks stopped or hung for spin-polarized iron.
- Read both spins of CP2K 2026 DOS files, which hold them in one file and of which only spin up had been read, and recognise metals there by their fractional occupations: Al and Co had shown gaps of 0.12 and 0.05 eV. Show Elk's spin–orbit DOS of a non-magnetic crystal as one total.
- Converge ABINIT cells with a vacuum gap: graphene, MoS2 and CrI3 kept a large potential residual, and an MoS2 relaxation stopped on the resulting noisy forces. Keep ABINIT spinor band counts even (a Bi2Se3 spin–orbit band run stopped) and give ABINIT band paths the Fermi level of their SCF, so spin-polarized paths report a gap.
- Quote the program's own error when ABINIT or QE stops, including ABINIT's abort file from other MPI ranks, and offer CG diagonalization when QE's Davidson stops on a singular overlap matrix.
- Report zero gap when a band touches the Fermi level, as at graphene's Dirac point (Elk had reported 0.13 eV), and read CP2K path gaps from the Fermi level: CP2K's band file mislabels the occupations of magnets, which made CrI3 look metallic.
- Planners now assign an obvious ferromagnetic order, or an antiferromagnetic order of two equal sites, themselves; see each UPF's functional and type; and name the programs that offer a method the chosen one lacks.
- Add Elk optics: the dielectric function on a dense mesh, and with a TDDFT kernel (RPA, ALDA or bootstrap) the response with local fields, which shows excitons such as LiF's. Add real-time TDDFT under a laser pulse, reporting the field, current, absorbed energy and a magnet's spin moment over time; a run with zero field checks that the moment stays constant.
- Run large insulating CP2K cells at Γ with orbital transformation (a 1000-atom silicon cell converged in 4 minutes on 256 cores), and Born–Oppenheimer molecular dynamics (NVT with a CSVR thermostat, or NVE) that reports temperature, energy drift, the final frame and g(r), and checks the second half for continued settling. Passing that check does not establish equilibrium. Later MD and electronic stages use the final MD frame, with fresh SCF calculations after the atoms move.
- Preserve CP2K trajectory coordinates in the program's cell frame. Keep the DDB from Γ-only ABINIT phonons, reject incomplete phonon tables, and check Elk spin-response timestamps. Magnetic Elk optics includes all three diagonal components by default.
- Add ABINIT phonons by density-functional perturbation theory. One job runs the perturbations on a q mesh, merges them with mrgddb and interpolates the dispersion and DOS with anaddb; nonmagnetic insulators also get Born charges, the electronic dielectric constant and the LO–TO splitting. QE and ABINIT phonon dispersions are drawn like band structures.
- Default QE hybrid SCF runs to `conv_thr` = 1e-6 Ry, which also ends the outer exact-exchange loop: with 1e-8 Ry, GaAs's exchange error levelled off near 1e-7 Ry and the run hit its time limit with the gap long settled.
- Align ordinary pw.x cells with the symmetry axes it searches. Preserve the supplied frame when Cartesian q points, spin directions, fields or directional cell constraints are specified. A cubic primitive cell from a CIF had shown pw.x 2 of GaAs's 24 symmetry operations, so an 8×8×8 SCF used 150 k points instead of 29, and phonons 24 q points instead of 8.
- Report how far QE and ABINIT phonons miss the acoustic sum rule and charge neutrality before these are imposed, and warn when that makes a result unreliable; QE phonon stages now also warn about imaginary branches. With SSSP's Ga and As UPFs, QE 7.6 gave GaAs 118 cm⁻¹ at Γ and wrong transverse branches at every density cutoff and k mesh tried, while PseudoDojo norm-conserving UPFs gave branches within 11 cm⁻¹ of ABINIT.
- Add `kshift` to QE, which moves the k mesh by half a step: on an 8×8×8 mesh through Γ, QE and ABINIT gave GaAs an electronic dielectric constant of 27–30, QE on the shifted mesh 13.6.
- Require norm-conserving UPFs for QE electron–phonon coupling: QE 7.6's ph.x stopped with a segmentation fault in that step with PAW UPFs for aluminium, while PseudoDojo norm-conserving ones ran through.
- Fix Elk details found on the cluster: lithium compounds use the finer radial mesh of Elk's own LiF examples (LiF had not converged with PBE), a TDDFT spectrum that leaves out zero frequency is read, and a laser run is no longer judged by the static-field iteration Elk writes before time zero.
- Run VASP HSE06 with its own screened exchange. With `HFRCUT = -1`, VASP 5.4.4 truncated the bare Coulomb kernel instead, and silicon came out with PBE0's gaps (1.97 eV, 4.0 eV at Γ); it now gives 1.31 and 3.34 eV. Only PBE0 keeps the truncation.
- Split VASP hybrid-functional runs into k-point groups (KPAR) that fit the job's tasks and k points. Without it, VASP 5.4.4 spread each k point over all ranks and rounded the band count up to their number: a silicon HSE06 SCF on 64 ranks took 22 minutes instead of 34 seconds, and its band path did not finish in two hours. A run whose task count no longer divides KPAR asks to be prepared again. Hybrid band paths now also run on VASP 5, which has no adaptively compressed exchange and ignores `LFOCKACE`; they had been refused there. VASP band plots now stop 0.1 eV below the highest computed band, as the other codes' plots do: with fewer bands, the highest one had drawn false kinks where uncomputed bands cross it, and its lowest point had traced the frame.
- Keep QE electron–phonon results whose interpolated α²F has a few negative weights at the lowest frequencies, as matdyn's Fourier interpolation leaves for narrow broadenings: a broadening is kept and reported when they stay within 1 % of its λ, and excluded beyond that. Aluminium had been refused for 0.64 % of λ in one of ten broadenings. Acoustic modes at Γ that ph.x leaves a few cm⁻¹ imaginary with zero coupling now reach lambda.x at zero frequency, recorded in the stage, instead of stopping the run; lambda.x would have turned them into NaN spectra. Electron–phonon runs prepared before the rotated pw.x frame continue to EPW.
- Copy into each QE stage only the files it reads from the run it continues: q2r, matdyn and lambda.x take its XML, and band, nscf and DOS stages its charge density without wavefunctions. ph.x's scratch had been copied into every later stage of an electron–phonon run, 53 GB each for aluminium, and a DOS stage copied 49 GB of Bi2Se3 nscf wavefunctions that dos.x does not read.
- Keep stages accepted by an earlier version usable for explanations and continuations: a field that a newer analysis adds, such as the phonon sum-rule check, no longer counts as an edited number. Every saved number must still match the fresh analysis.
- Accept lambda.x tables in which a broadening's coupling is too weak for the chosen μ* to give a McMillan Tc; lambda.x prints asterisks there, which had stopped a coarse aluminium check. That broadening is reported without a Tc.
- Pad remote commands of about 8 KB, which OpenSSH's connection sharing on macOS cannot send (`mm_send_fd: sendmsg(2): Message too long`). Commands of 8084–8124 characters failed every time, and an electron–phonon run's output collection on Arrhenius had hit that range.
- Read isotropic EPW gap and Tc runs from EPW 6.0 and 6.1 (QE 7.5 and 7.6) as well as 5.9. EPW 6 renamed its Allen–Dynes estimate the "McMillan expression" and prints it with fewer digits, so niobium's finished run on Arrhenius had been reported as not finishing. Anisotropic runs are still read for EPW 5.9 only.
- Keep the scripts DFT Agent runs on the cluster compatible with Python 3.6. The VASP hybrid warm start used a Python 3.10 feature and stopped on clusters with Python 3.9. Its PBE seed now uses `ISYM = 2` when the hybrid uses 3, which reduces the k-points the same way: VASP 5.4.4 stops a PBE run with `ISYM = 3`.
- Give the QE, Elk, ABINIT and CP2K planners the programs' own manuals and examples for the version an environment runs: QE's input descriptions (`INPUT_*.def`) of the programs DFT Agent runs with its official PW, PHonon, PP, NEB and EPW examples, Elk's input-block and task reference and its example inputs from the pinned release, ABINIT's input variables (abinit and anaddb), tutorials, topic pages and tutorial inputs from the pinned release, CP2K's keyword reference from the installed program (`cp2k --xml`) with its documentation pages and example inputs from a pinned release, and DFT Agent's own cluster checks. They are downloaded on first use and searched locally. The planner gets a few matching excerpts and lists them in the plan; in Automatic mode the agent searches and reads them. Nothing is bundled, as the texts are GPL. Native QE namelist options in a plan are checked against the input description of the environment's QE version, so a misspelt or misplaced name, such as mixing_beta under SYSTEM, is a question before submission instead of a failed job. The ABINIT planner now also knows which `occopt` each `electronic_type` writes, so a request in ABINIT's own terms, such as occopt 7 with tsmear 0.01 Ha, maps to its settings instead of being declined.
- Say which host failed and where a verified copy can go when a pseudopotential download fails, instead of showing a traceback.
- Show the warnings of ABINIT, CP2K and Elk steps with their results, and pass them to the planner.
- Simplify the interface: setup steps use short forms instead of chat bubbles, the project header is one row, the modes are named Automatic and Step by step, Settings groups the project, archive, storage and the classic workbench, and more labels are translated.

## 0.4.4 — 2026-10-19

- Organize files, conversations and calculations in separate projects.
- Guide model and cluster setup, with Codex CLI, Claude Code CLI and API connections.
- Use CLI agent tools to plan, prepare, revise and analyze work in a project. Review and submit jobs in the app.
- Connect VASP, QE, Wannier90 and Python steps through checked file transfers.
- Detect QE build tools, review installation settings and follow the build from Connections.
- Preserve calculation attempts, QE installation progress and earlier runs when reconnecting or repairing.
- Reuse Windows password/key + verification-code sessions across background jobs; ask for fresh sign-in after disconnection.
- Update the desktop interface and installation checks for macOS and Windows.

## 0.4.3 — 2026-10-14

- Add Quantum ESPRESSO installation, public UPFs and a VASP/QE switch.
- Plan and run QE calculations through conversation, including phonons, NEB and electron–phonon coupling.
- Add Wannier/EPW spectra, isotropic Eliashberg gaps and Tc brackets, and anisotropic gaps.
- Add a bounded single-band Hubbard RPA pairing workflow with explicit model inputs.
- Continue from accepted stages, preserve frozen inputs during repair, and verify collected files before analysis.
- Include raw outputs, numerical tables and execution receipts in downloads. See [QE validation](https://github.com/cuiqirui99/DFT-AGENT/blob/v0.4.7/validation/qe-0.4.3/README.md) for tested scope and limits.

## 0.4.2 — 2026-10-10

- Add desktop packaging for Apple Silicon Macs (`.dmg`) and Windows x64 (`.exe`), including Python and model SDKs. Installation and platform acceptance are tracked separately from publication.
- Prepare and review inputs without a cluster; attach cluster settings at submission.
- Load four completed sample runs, including SrTiO3 with a 353-point band path.
- Show periodic crystals with separate lattice axes and element labels.
- Use denser band paths and export plots as PNG, PDF and SVG.
- Correct VASP XML ionic energies in relaxation plots and CSV files; refresh older plots from saved outputs.
- Add CSV downloads beside plots and show raw files directly.
- Return projected DOS, forces, stress, convergence tables and selected cluster files.
- Detect partitions, accounts, VASP modules and POTCAR folders from the cluster, with presets for known clusters.
- Remember API keys in the system keychain on request; `dft-agent key` manages them.
- Open the browser automatically and hide the Streamlit toolbar.
- Move settings to `~/.dft-agent/` and runs to `~/dft-agent-runs/`; earlier locations keep working.
- Show runs as a table, cluster checks as a checklist with fixes, and clearer errors.
- Add screenshots, a Chinese README, an install guide and a Windows guide.
- Notice new releases in the app.
- Interactive 3D structure viewer with a static fallback.
- Resume monitoring at startup and notify when a run finishes.
- Switch the interface between English and Chinese.
- Connect from native Windows with bundled SSH/SFTP support; WSL remains optional.
- Preserve cluster configurations and unfinished input fields when switching configuration files or interface language.
- Preserve launch commands and environment prerequisites during cluster detection, verify keychain deletion, and send Discord-compatible notifications.
- Document desktop and source installation.

## 0.4.1 — 2026-10-09

- Generate k meshes from cell size and detect vacuum directions.
- Choose smearing, symmetry and PAW defaults with explicit overrides.
- Start hybrid calculations from a checked PBE WAVECAR.
- Support multiple nodes and extra Slurm resource options.
- Use structured Claude output and specific provider errors.
- Preserve prepared calculations when upgrading.

## 0.4.0 — 2026-10-09

- Plan structure edits and calculations in one conversation.
- Choose methods by stage and compare magnetic orders, U values and strains.
- Extract sampled band gaps and continue from accepted structures.
- Connect scientific checks to planning and preserve stage settings during repair.

## 0.3.3 — 2026-10-09

- Add Claude, Qwen, Grok, GLM and DeepSeek providers.
- Keep each provider's credentials separate.
- Include setup instructions and token counts for the new providers.

## 0.3.2 — 2026-10-09

- Add model setup, API key and token billing instructions.
- Walk through a first plan without a cluster.
- Show provider help in Model and disable unused Codex fields.

## 0.3.1 — 2026-10-09

- Include checked guidance, calculation cases and repair examples.
- Search memory and import selected local records.
- Keep rejected and unverified lessons out of recommendations.

## 0.3.0 — 2026-10-09

- Restore scientific guidance and relevant run history in planning.
- Review failed runs and prepare bounded repairs.
- Edit structures through conversation and convert CIF/POSCAR.
- Add nine structures from earlier cluster calculations.
- Keep model context compact and record reported token use.

## 0.2.1 — 2026-10-07

- Explain results and answer follow-up questions.
- Save plan revisions and retain them after a failed model request.

## 0.2.0 — 2026-10-07

- Plan and revise calculations with a language model.
- Add magnetism, SOC, DFT+U, HSE06 and PBE0.
- Chain calculations and compare magnetic seeds.

## 0.1.3 — 2026-10-07

- Renamed to DFT Agent.

## 0.1.2 — 2026-10-07

- Shorter text.

## 0.1.1 — 2026-10-07

- English UI and docs.

## 0.1.0 — 2026-10-07

- Initial release: relax, SCF, bands and DOS.
- Job recovery, structure preview and result downloads.

[Validation](docs/validation-0.5.0.md) · [Earlier checks](docs/validation.md)
