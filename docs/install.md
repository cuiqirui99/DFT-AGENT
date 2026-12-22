# Install

Download the **Mac stable** or **Windows x64 beta** installer from
[v0.5.1](https://github.com/cuiqirui99/DFT-AGENT/releases/tag/v0.5.1).

## Desktop app

For **Apple Silicon Macs with macOS 14 or later**: open the `.dmg`, drag
**DFT Agent** to Applications, then launch it. Python, scientific libraries
and model SDKs are included.

The app is signed ad hoc and not notarized, so macOS stops the first launch
of a downloaded copy. For a download you trust, try to open the app once,
then open **System Settings → Privacy & Security**, click **Open Anyway** and
confirm. See [Apple's instructions](https://support.apple.com/102445).
A managed Mac may require your IT team's approval.

The **Windows x64 beta** has a separate `.exe` installer. It installs for your
user account and includes Python and scientific libraries. Follow the
[Windows beta guide](windows.md) for installation and Microsoft WebView2 setup.

## First use

1. Create a project, then open **Connections → Model** to connect Codex CLI,
   Claude Code CLI or an API provider. The app tests the connection with a real
   request. The app can open the official CLI installer and sign-in. [Model setup](models.md).
2. Open **Cluster** and enter `ssh name@host`. Follow the password or login-code
   prompts that apply to your site. The app then sets up the cluster's software;
   follow it in **Connections → Software**.
3. Return to chat, import a structure under **Structures and runs → Structures →
   Add a structure → Upload**, and describe the calculation. Review **Prepare inputs**
   before **Submit**.

For offline samples and manual preparation, open **Settings → Classic workbench**.
The previous **Runs**, **New calculation** and **Cluster setup** pages remain there.

## Your first cluster setup

The **Cluster** guide asks for the SSH host and username, tries existing keys,
then requests a password or login code only when required. Passwords are saved
in the system keychain; codes are temporary. **Sign in through a terminal instead**
is available for unusual login prompts.

The authenticated session is reused for later commands and background workers.
Login codes are not saved. When a session expires, return to **Connections →
Cluster** to sign in again, then use **Reconnect** on the affected task.

After the sign-in the app sets the cluster up by itself. It probes the cluster
read-only: scheduler commands and their versions, partitions, the module
listing, compilers, MPI, glibc and storage. From that output the connected model
judges which scheduler submits jobs, which partition and account to use, and
which module or program provides each code. The app then checks the judgement.
It runs the chosen module loads and version commands on the login node, submits
a short test job for VASP, Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA, LAMMPS
and UppASD and reads its state, and checks Python, Wannier90 and RSPt on the
login node. Only a passed test or check marks a program **Verified** in
**Connections → Software**. The scheduler judgement counts as confirmed once the
first test job has finished. With a connected model, a Slurm cluster that ships
PBS-style wrappers (qsub, qstat, qdel beside sbatch) needs no manual choice.
Notes you write under **Notes about this cluster for the model** are read at the
next check.

VASP and RSPt use your existing installations. Once VASP and its POTCAR folder
are found, the app starts its check without a separate license confirmation.
If an automatically chosen VASP fails its test, setup can try another detected
module or installation under your home or work folder. Each alternative must
pass its own test. A VASP executable you explicitly select stays selected. Refused or
cancelled jobs and missing results remain **Not tested**; they do not by
themselves trigger a replacement installation.

For Python, setup tries scientific modules and existing conda/venv environments,
then checks NumPy with a small calculation. If none works and automatic
installation is enabled, it can create a separate NumPy/SciPy environment under
the cluster work folder after checking available storage. Existing Python
environments are preserved. The Python bundled with the desktop app does not
replace the cluster's Python.

The automatic setup starts only within an hour of a sign-in or a successful
connection test. For a cluster saved by an earlier version,
**Connections → Software** asks you to press **Test connection** first.

Missing or broken open-source programs are offered for installation one by
one; tick **Install missing open-source software automatically** to let the
app install them without asking. Automatic engine installation needs a storage quota
that the app can read and enough room under it; otherwise the program stays
**Not installed** with a note. **Install** under **Details** works without a
readable quota, using the file system's free space, but not when the space
read is too small or no free space could be read. A failed installation is
not started again automatically for a week unless its inputs change;
**Install** starts it at once.

This version cannot submit jobs to LSF or SGE. When the model finds one of them,
the automatic setup stops and says so. If Slurm or PBS also runs on such a
cluster, choose it under **Connections → Cluster → Scheduler** and add the
software under **Manual setup**. Without a connected model, or when the model
does not answer, the built-in rules detect the scheduler. When they find both
Slurm and PBS commands, as on a Slurm cluster with PBS-style wrappers, choose
the scheduler there yourself. A cluster set up by the built-in rules is checked
again with the model once, after a later model connection test succeeds;
connecting a model includes this test. This check also needs a sign-in or a
successful connection test of the cluster within the last hour; otherwise
**Connections → Software** asks you to press **Test connection**. Installing a
program or turning on automatic installation afterwards does not repeat it.
The remote machine needs Python, Bash and the scheduler's commands.

| Setting | Where to get it |
| --- | --- |
| SSH host, user, port | Your cluster's login address and personal account. These are separate from your model account. |
| Work folder | Detected automatically when unset. To choose one yourself, enter an absolute writable path on the cluster. |
| Partition or queue, account | Your cluster portal or a working job example. The account identifies the compute allocation. |
| Program command and module commands | The launch and environment lines from a working VASP or QE job. |
| Tasks, nodes, time | Resources allowed by your allocation and suitable for the calculation. |
| POTCAR or UPF folder | Your licensed VASP library or the directory holding the QE pseudopotentials. |

The verified environments appear after the check. Use **Manual setup** under
**Connections → Software** to add or change an environment yourself. Its
**Options → Additional settings (JSON)** accepts site-specific settings such as
`account`, `setup_commands` and `extra_sbatch`.
For example, `{"account": "my-allocation", "extra_sbatch": ["--mem=16G"]}`.
Use only values accepted by your site. Keep scheduler directives out of module
commands. The connection test itself submits no job and does not prove
allocation access; a passed test job shows that its partition and account
accept jobs. Submission errors remain visible on the task.

### VASP potentials

Detection looks for existing licensed PAW libraries through environment
variables, VASP modules and common locations under your home, work and site
software directories. PBE libraries are preferred. You can still enter a path
under **Connections → Software**: use `/path/to/potpaw_PBE` for a library
containing `/path/to/potpaw_PBE/Si/POTCAR`.

Discovery also keeps libraries without Si. The VASP setup test uses silicon
and needs its selected potential (`Si/POTCAR` by default, or the configured Si
variant). Without it, that test cannot mark the environment **Verified**.
A matching detected VASP can still prepare another material with
`task --cluster` or `prepare --cluster`; `--require vasp` still needs a passed test.

Before submission, the app checks that every POTCAR label needed by the material,
including variants such as `Fe_pv`, is present, nonempty and readable in one
library, then joins them in POSCAR element order on the cluster. If an
automatically selected PBE library is incomplete, the first stage can use
another detected PBE library containing
the full set. That choice stays fixed for later stages. An explicit library
choice is preserved; the app never mixes libraries or downloads POTCARs.
Leave the element mapping unset to use the defaults, or supply `potcar_symbols`
when your library requires specific variants. POTCAR contents are not sent to
the model. Local folder/archive import is not supported.

### Install Quantum ESPRESSO

When QE is missing, **Connections → Software** offers **Install** for it, unless
automatic installation is on. The app then runs one installation job in your
cluster account and storage, followed by a small test. ABINIT, CP2K, Elk,
SIESTA, LAMMPS and UppASD are offered the same way.

If the app's own installation does not suit your cluster, open **Connections →
Cluster → Advanced installation**. While QE is missing, it shows **Install Quantum
ESPRESSO**. Enter the build partition and account, adjust module commands if
needed, and click **Plan the build**. Review the destination and resources, tick
the confirmation box, then **Start the build**. **Check the build** shows progress
or an error; a completed build adds its own QE environment.

In any managed installer, use **Scheduler options** for required memory, QoS or constraints, one option per line.

The agent can plan an installation. It can start one only while you have turned
on automatic installation. Building QE requires a compatible MPI Fortran
toolchain and source-download access.
Cluster restrictions or missing dependencies may need administrator help.
Public PBE UPFs can be installed for a task with **Install public UPFs**;
check that the selected potentials suit the calculation, especially SOC.
[QE methods and setup](qe.md).

## Command line

Both desktop installers include the CLI. On **macOS**, define this shortcut in
Terminal for the current shell:

```bash
dft-agent() { "/Applications/DFT Agent.app/Contents/MacOS/DFT Agent" --cli "$@"; }
dft-agent --help
```

On **Windows**, define it in PowerShell:

```powershell
function dft-agent { & "$env:LOCALAPPDATA\Programs\DFT Agent\DFT Agent.exe" --cli @args }
dft-agent --help
```

Adjust the application path if you installed elsewhere. No separate local
Python installation is needed. To register and configure a new connection in
one command, replace the example host and SSH username with your own.

```text
dft-agent setup "My cluster" --host login.example.org --user alice --provider codex --install-missing --require vasp python
```

`--workdir` is optional: setup finds a work folder, software environments and
existing POTCAR libraries. Explicit or saved work folders take priority.
Otherwise, a bounded search checks writable paths owned by your cluster user,
free space and any readable quota. Existing folders with `runs` and
`software-checks` are preferred. For similar candidates, a connected model can
help choose using anonymous details, without account names or paths.
`$HOME/dft-agent` is the final fallback if suitable. To choose a folder yourself
when registering, add `--workdir /scratch/alice/dft-agent`.
Change an already saved folder in the connection settings.

`--provider codex` uses your installed, signed-in Codex CLI for this setup only.
No desktop clicks are needed. Without `--provider`, setup uses a connected
model when available; if no model is available or its request fails, it uses
the built-in detection rules. `--install-missing` allows installation of
supported missing open-source programs. Setup also looks for prior installations
under the work folder. If a test fails, the model can try a different program
or loading sequence while retaining the settings of programs that passed.

New connections use your SSH keys or agent. On macOS you can also supply
`--control-path /absolute/path/to/socket` for an authenticated SSH connection.
For password sign-in, add `--save-password` when creating the connection.
The terminal hides your input and saves the password in the system credential
store. Omit that flag when using a saved connection. Enter one-time codes at
the prompt. Keep passwords and codes out of command arguments.

For a saved connection, use its name, host or ID. The first command lists
connections, the second runs or resumes setup, and the third reads the result.

```text
dft-agent setup
dft-agent setup "My cluster" --provider codex --install-missing --require vasp python
dft-agent setup "My cluster" --status
```

Setup connects to that cluster, finds software and waits for the same checks
used by the desktop, including small jobs charged to your allocation.
`--status` only reads the last saved result, without connecting or submitting.
`--require` returns a nonzero exit code if any named program is unverified;
it does not limit which programs setup checks.

For ABINIT, CP2K, Elk, SIESTA and LAMMPS, setup can copy matching files
from the installed library into a separate test folder. It checks the size
and SHA-256 digest before reusing a file and leaves the original alone.

If MPI fails to start during an automatic Slurm test of Quantum ESPRESSO,
ABINIT, CP2K, SIESTA or LAMMPS, setup can retry once with `mpirun`. This
applies to plain `srun` commands with an absolute program path. Setup keeps
the same program and module settings and uses the new launcher only after
its test passes. Manual settings and submitted calculations are unchanged.

A verified environment is preferred. VASP `task --cluster` and `prepare --cluster` can
also use a detected installation whose executable, module commands and POTCAR
folder match the saved configuration and current connection, even if its
setup test has not passed. This does not mark it verified or change `--require`.
The scheduler, program runtime and full POTCAR checks still apply.
Use the same connection name to prepare a run.
For VASP, use a local CIF or POSCAR. For Python, use a single script.

```text
dft-agent prepare Si.cif runs/si --cluster "My cluster" --task scf
dft-agent prepare analysis.py runs/analysis --cluster "My cluster" --task python --output result.json
```

Review the inputs, then submit one run with `dft-agent watch runs/si` or
`dft-agent watch runs/analysis`. No separate `cluster.json` is needed.
In Bash, add `--resources '{"tasks":2,"walltime":"00:10:00"}'` to the
VASP preparation command to set the allocation for that run only.
See the [VASP and Python examples](examples.md) or the [QE commands](qe.md#command-line).

To allow installation of missing or genuinely failed supported open-source
programs, opt in with:

```text
dft-agent setup "My cluster" --install-missing --require qe python
```

This choice is saved for that connection. Run
`dft-agent setup "My cluster" --no-install-missing` to disable automatic
installation and recheck the cluster. VASP and RSPt require existing installations.

Setup first tests existing Python environments. If none supplies working NumPy
and installation is enabled, it creates a separate environment under
`software/` in the remote work folder. It checks NumPy and SciPy by solving
a small linear system. On Paracloud Linux x86-64 with standard CPython 3.11
to 3.13, it tries the Tsinghua PyPI mirror first and PyPI second. Both must
match the same pinned SHA-256 hashes. Other systems use PyPI directly.

To select your existing VASP executable and potentials:

```text
dft-agent setup "My cluster" --vasp /path/to/vasp_std --potcar-root /path/to/potpaw_PBE --require vasp
```

These are absolute paths on the cluster, including when you run the CLI on
Windows. Your authorized VASP installation and potentials are still required.
The app asks for no separate license file or confirmation; VASP's own runtime
requirements still apply. Use `--account ALLOCATION` and
`--partition QUEUE` when the automatic choices need adjustment. Once the
connection is saved, repeat `setup` with the same software options after an
interruption to follow the existing checks or installation without submitting
them again. Different software settings are rejected while that setup is
unfinished.

[CLI examples](examples.md).

## Files and updates

| What | Location |
| --- | --- |
| Project index, conversations and connections | `~/.dft-agent/workspace.sqlite3` |
| Project files, runs and artifacts | `~/.dft-agent/projects/` |
| Preferences and desktop log | `~/.dft-agent/` |
| Legacy cluster settings | `~/.dft-agent/cluster.json` |
| Legacy runs | `~/dft-agent-runs/` |

Older settings under `~/.config/vasp-slurm-agent/` are copied on first start;
an existing `~/vasp-slurm-agent-runs/` folder continues to be used.
`DFT_AGENT_HOME` changes the workspace location. `DFT_AGENT_CONFIG` and
`DFT_AGENT_RUNS` apply to the legacy configuration and run folders.

Close the app before installing a newer version. Keep settings and run
folders to retain your work. Opening a pre-0.5.0 workspace with 0.5.1 upgrades
it; versions 0.4.4 to 0.4.9 then report "This workspace requires a newer DFT
Agent version." and cannot open it. Copy `~/.dft-agent` first if you may want to
go back. Each published version gets its own tag and Release; earlier tags,
releases and assets remain available and unchanged.

To remove the desktop app, move it to the Trash on macOS or uninstall it through
Windows **Settings → Apps**. Keep the folders above unless
you also want to remove your settings and results. Use **Connections → Saved connections → Manage connection
→ Revoke** to disable a connection and remove its stored credential before
uninstalling. Check any reported keychain cleanup error. Legacy remembered keys
have separate controls in the legacy workbench.
