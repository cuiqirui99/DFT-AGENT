# Quickstart

## 1. Install and create a project

Choose your installer from [v0.5.1](https://github.com/cuiqirui99/DFT-AGENT/releases/tag/v0.5.1).
On Mac, open the `.dmg`, drag **DFT Agent** to Applications, and launch it.
Allow its first launch under **System Settings → Privacy & Security**.
On Windows, run the **Windows x64 beta** `.exe` installer and open DFT Agent
from the Start menu. Python and model SDKs are included.
[Installation help](install.md#desktop-app) · [Windows beta setup](windows.md).

Click **Create your first project**, enter a name, then **Create project**.
Each project has its own conversations, files and calculations. Use
**New project** for another study and **New conversation** for a new chat
within the selected project.

## 2. Connect a model

Open **Connections → Model**:

- **Codex CLI or Claude Code CLI:** uses a ChatGPT or Claude plan you already
  have. Each card shows its next step; **Install and sign in** opens a terminal
  window that installs the CLI and starts its sign-in in your browser. When you
  have signed in, the card offers **Connect**.
- **API:** choose a provider, paste its API key and click **Connect**. The app
  checks the region and available models. **Compatible API** also needs the
  address and model name from your provider.
- **Local model:** start a compatible local server, select it and click **Connect**.
  Use **Other local server** for a custom address or port.

The connection test makes a real model request. Saved connections can be
checked again with **Test connection**. API keys are stored in the system
keychain. Do not enter them in chat. [Account and token guide](models.md).

Codex and Claude CLI connections offer **Automatic** mode, which lets the CLI use
project tools across several steps. **Step by step** uses checked actions one
message at a time and is also used by API providers. Both require input review
before a calculation is submitted.

## 3. Connect your cluster and software

In **Connections → Cluster**, enter your SSH address, for example
`ssh name@cluster.example.org`. If you enter only a host, the app asks for
your username. SSH keys are tried first; a secure password field appears
when needed. Clusters that require a login code prompt for it separately.
The authenticated session is reused by later actions and background workers.
Codes are not saved. If the session expires, return to
**Connections → Cluster**, sign in again, then reconnect the affected task.

You can also configure a saved connection from the [bundled CLI](install.md#command-line):

```text
dft-agent setup "My cluster" --provider codex --install-missing --require vasp python
```

This uses your installed, signed-in Codex CLI and needs no desktop clicks.
Omit `--provider` to use a connected model, or the built-in rules when none is
available. Setup discovers existing software and allows supported missing
open-source programs to be installed; `--require` still requires passed checks.

After sign-in the app sets the cluster up by itself. It reads the cluster
read-only, and the connected model judges the scheduler, the partition and
account, and the module or program for each code. The app then submits a short
test job for VASP, Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA, LAMMPS and
UppASD, and checks Python, Wannier90 and RSPt on the login node.
Follow the progress in **Connections → Software**, where each program shows its
status. For a cluster saved by an earlier version, the setup starts when you
press **Test connection** there. Installations and test jobs use the
**Work folder** shown under **Connections → Cluster**; change it there if your
site needs another directory.

Missing open-source programs (Quantum ESPRESSO, ABINIT, CP2K, Elk, SIESTA,
LAMMPS and UppASD) are offered one by one: the app asks before installing each
one and shows an **Install** button. Each installation runs one job in your
cluster account and storage, then a small test. Tick **Install missing
open-source software automatically** to skip the question; automatic
installation needs a storage quota that the app can read.
VASP and RSPt use your own installation. Detection checks modules and existing
directories for VASP and its licensed PAW library; a manually entered path
under **Connections → Software** remains supported. Before submission, all
required potentials must be available in one library.
[POTCAR selection](install.md#vasp-potentials).
If RSPt is not found, enter its program path under **Connections → Software**.

If the automatic setup does not suit your cluster, use **Manual setup** under
**Connections → Software** to add or change an environment. **Connections →
Cluster → Advanced installation** keeps the manual installers: while QE is
missing, **Install Quantum ESPRESSO** lets you check the partition, account and
module commands, click **Plan the build**, review it, then confirm **Start the
build**. Compatible compilers, MPI and access to source downloads are required.
Check progress with **Check the build**.
[Installation details](install.md#your-first-cluster-setup).

## 4. Describe, review and submit

1. Return with **Back to chat**. Upload a CIF or POSCAR under **Structures and runs →
   Structures → Add a structure → Upload**, or describe a structure to build. Inspect
   it in the viewer before continuing. [Structure tools](structures.md).
2. Describe the calculation, including the engine if you have a preference.
   Answer questions and request changes in the same message box.
3. Open **Tasks** to select a workflow and step. Check its plan and environment.
   The engine belongs to each step, so one project can combine supported codes.
4. Click **Prepare inputs**. Review the generated inputs and resources.
5. Tick **I reviewed the inputs and resources.** and click **Submit**.

For RSPt, check each stage's k-point mesh, spin and SOC settings, convergence
thresholds and allocated resources. The input viewer includes `symt.inp` and
the recorded parameters used by the runner. [RSPt inputs and workflow](rspt.md#review-inputs-and-run).

Planning and preparing inputs do not submit a calculation. Each submitted
attempt keeps its inputs and history; revising a task does not overwrite an
older run.

## 5. Follow results and continue

Use **Tasks → Refresh status** to update progress. **Structures and runs →
Calculations** shows each step's status and the selected run's plots, tables and
retained outputs; **Program output** there shows the logs. Use **Prepare download**
to create a results archive where offered.
POTCAR is excluded from shared archives; large restart files remain on the cluster.

Open **Attach results**, select runs under **Results to discuss** and ask about
them in chat. You can request a follow-up calculation from a completed stage;
review and submit its new inputs before it runs. After an interruption, sign in
to the cluster again if needed. **Job controls → Reconnect** checks the existing
jobs; **Resume monitoring** restarts the worker and continues the same run's
remaining approved stages.
**Cancel this calculation → Cancel job** requests cancellation of the selected attempt.

Closing the app does not cancel submitted jobs. Keep the computer running
and connected for local monitoring and subsequent stages. Project files and
history are kept under `~/.dft-agent/`; see [storage and updates](install.md#files-and-updates).

## Classic workbench

Open **Settings → Classic workbench** for the previous interface, manual
preparation, sample runs and the Memory browser. Its **New calculation**,
**Cluster setup** and **Runs** instructions belong to that view.

For an offline tour, use **Runs → Load sample runs** there. Result explanations
still use your model account. [Workflows](workflows.md), [QE](qe.md) and
[CLI examples](examples.md) cover the solver-specific controls and commands.
