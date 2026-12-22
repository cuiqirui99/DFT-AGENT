# CLI examples

Use the [bundled CLI](install.md#command-line) on macOS or Windows. Download the
[example files](https://github.com/cuiqirui99/DFT-AGENT/tree/v0.4.7/examples) into an
`examples` folder, or replace their paths below with your own CIF or POSCAR.
More inputs are listed in [Structures](structures.md).

Register the cluster once with [setup](install.md#command-line). For a saved
connection and an installed, signed-in Codex CLI, configure it in one command
without opening the desktop:

```text
dft-agent setup "My cluster" --provider codex --install-missing --require vasp python
```

If interrupted, repeat the same command to follow the existing checks or
installation. Keep the same options while that setup is unfinished.

Replace `My cluster` with the saved name or ID. Without `--provider`, setup uses
a connected model or the built-in rules. Verified environments are preferred.
VASP `task --cluster` and `prepare --cluster` can also use a detected installation
matching the saved configuration, without claiming that its setup test passed.
`--require` still requires passed checks. The VASP setup test needs the selected
Si potential; a real material needs its own complete set of POTCAR labels,
which need not include Si. See [POTCAR selection](install.md#vasp-potentials).
To use an existing configuration file, replace `--cluster "My cluster"`
with `--config cluster.json` in the VASP examples. Check the PBE defaults for your system.

## Python

Save this example as `analysis.py`.

```python
import json
from pathlib import Path
import numpy as np

values = np.linalg.eigvalsh([[2., 1.], [1., 2.]])
Path("result.json").write_text(json.dumps(values.tolist()))
```

Prepare the files locally. Review the generated job, then run `watch` to submit it.

```text
dft-agent prepare analysis.py runs/analysis --cluster "My cluster" --task python --output result.json
dft-agent watch runs/analysis
```

Check `runs/analysis/01_python/outputs/result.json` for values close to 1 and 3.
Repeat `--output` for each required file. The status `completed_unverified`
means the script finished. Check the numbers before using them.

## Prepare locally

Use a new directory for each run. `prepare` submits nothing.

**Plan with a model**

```bash
dft-agent task examples/Si.cif "Relax, then calculate PBE bands and DOS" \
  --cluster "My cluster" --provider codex --output proposal.json
dft-agent prepare examples/Si.cif runs/si-plan --cluster "My cluster" \
  --plan proposal.json
```

For an API, use `--provider responses --model MODEL` and set `OPENAI_API_KEY`.
For a compatible service, use `--provider chat_completions --base-url URL`.
Inspect the proposal before preparing it. A plan is bound to its source file.

Revise it before preparation:

```bash
dft-agent task examples/Si.cif "Use a 6x6x6 mesh" \
  --previous proposal.json --cluster "My cluster" --provider codex --output revised.json
```

**Edit a structure**

```bash
dft-agent structure-plan examples/Si.cif "Make a 2x2x1 supercell" \
  --provider codex --output edit.json
dft-agent structure-plan examples/Si.cif "Use 3x2x1 instead" \
  --previous edit.json --provider codex --output revised-edit.json
dft-agent prepare-structure examples/Si.cif edited --plan revised-edit.json
```

Review the plan before applying it. Use `edited/POSCAR` for the calculation.
For conversion without a model: `dft-agent convert examples/Si.cif converted`.

**Si: HSE06 bands**

```bash
dft-agent prepare examples/Si.cif runs/si-hse --cluster "My cluster" \
  --task bands --parameters '{"functional": "HSE06", "mesh": [2, 2, 2]}'
```

**Compare magnetic seeds**

```bash
dft-agent prepare Fe.cif runs/fe --cluster "My cluster" \
  --task scf --magnetic-states NM FM AFM
```

Supply your own Fe structure. See [Methods](methods.md) for moments, SOC and U/J.

**Si: relax atoms and cell**

```bash
dft-agent prepare examples/Si.cif runs/si-relax --cluster "My cluster" \
  --task relax --parameters '{"cell_relax": true}'
```

Omit `--parameters` to keep the cell fixed.

**Al: SCF**

```bash
dft-agent prepare examples/Al.cif runs/al-scf --cluster "My cluster" --task scf
```

**MgO: SCF, then DOS**

```bash
dft-agent prepare examples/MgO.cif runs/mgo-dos --cluster "My cluster" --task dos
```

SCF and DOS use the supplied structure without relaxing it.

## Submit

Review `config.json` and each stage's `inputs/INCAR`, `KPOINTS` and `POSCAR`.
To change settings, prepare a new run. Choose the matching command:

```bash
dft-agent watch runs/si-relax
dft-agent watch runs/al-scf
dft-agent watch runs/mgo-dos
```

**`watch` submits the calculation.** Add `--password` for a private prompt.

## Status, recovery and download

```bash
dft-agent status runs/si-relax
dft-agent explain runs/si-relax --provider codex
dft-agent resume runs/si-relax
dft-agent bundle runs/si-relax
```

`status` reads saved progress. `resume` reconnects to the same run; inspect
`needs_attention` errors first. Substitute the Al or MgO directory as needed.
`explain` reads saved results without submitting a job. Use `--question` to ask
about a specific result.

| Run | Results |
|---|---|
| Si | `runs/si-relax/01_relax/outputs/`: `final_structure.cif`, `relax_energy.csv`, `relax_energy.png`, `result.json` |
| Al | `runs/al-scf/01_scf/outputs/`: `result.json`, `final_structure.cif` |
| MgO | `runs/mgo-dos/02_dos/outputs/`: `dos.csv`, `dos.png`, `result.json`; SCF results in `01_scf/outputs/` |

`bundle` writes `results.zip` with inputs, retained outputs, plots and `run.json`.
Check the saved status before using results. POTCAR is excluded; CHGCAR and
WAVECAR stay remote.
