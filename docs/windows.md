# Windows beta

[Download DFT-Agent-0.5.1-Windows-x64-beta.exe](https://github.com/cuiqirui99/DFT-AGENT/releases/download/v0.5.1/DFT-Agent-0.5.1-Windows-x64-beta.exe).

The Windows x64 app is a beta. End-to-end testing with a live model account,
cluster sign-in and job submission from Windows is still pending.
See the [0.5.1 checks](validation-0.5.1.md) for the tests completed so far.

## Install

The beta installer is unsigned. Compare its SHA-256 with the value in the
release's `SHA256SUMS` file before running it. In PowerShell, open the folder
containing the download and run

```powershell
Get-FileHash .\DFT-Agent-0.5.1-Windows-x64-beta.exe -Algorithm SHA256
```

1. Close an earlier DFT Agent window and run the `.exe` installer.
2. Follow the installer. The default destination is
   `%LOCALAPPDATA%\Programs\DFT Agent`, under your Windows account.
3. If Microsoft WebView2 is missing, the installer downloads and installs it.
   This step needs internet access. If it fails, check your connection or proxy
   and retry. For an offline machine, install Microsoft's **Evergreen Standalone
   Installer, x64**, then run the DFT Agent installer again.
   [Microsoft WebView2](https://developer.microsoft.com/microsoft-edge/webview2/).
4. Open **DFT Agent** from the Start menu. A desktop shortcut is optional during
   installation.

Python, scientific libraries and model SDKs are included. Calculations run on
your connected cluster. Create a project, connect a model, then sign in to the
cluster and review its software settings. Follow the [quickstart](quickstart.md)
for input review and submission.

## Command line

The installed app also includes the CLI. In PowerShell:

```powershell
function dft-agent { & "$env:LOCALAPPDATA\Programs\DFT Agent\DFT Agent.exe" --cli @args }
dft-agent setup "My cluster" --host login.example.org --user alice --provider codex --install-missing --require vasp python
dft-agent setup "My cluster" --status
```

The example uses a signed-in Codex CLI to interpret cluster probes and failed checks.
Omit `--provider codex` to use the connected model or built-in detection.
Adjust the executable path if you chose another installation folder. Replace
the example host and SSH username. Setup finds the remote work folder, software
environments and existing POTCAR libraries. Explicit or saved folders take
priority; add `--workdir /scratch/alice/dft-agent` to choose one yourself.
See the [folder selection rules](install.md#command-line).
New connections use SSH keys or an agent. For password access, add `--save-password` the first time
and type the password at the hidden prompt. Windows Credential Manager
stores the password. Verification codes are temporary.
Run `dft-agent setup` to list saved connections and
`dft-agent setup "My cluster" --require vasp python` to test one.
`--status` reads the last result without connecting. Setup checks all programs
and returns a nonzero exit code if a required program remains unverified.

After verification, use `--cluster` with the same name. For example, save
the [Python example](examples.md#python) as `analysis.py`, then run the first
command to prepare the job and the second to submit it.

```powershell
dft-agent prepare analysis.py runs/analysis --cluster "My cluster" --task python --output result.json
dft-agent watch runs/analysis
```

The `--install-missing` flag enables automatic installation of supported missing
or failed open-source programs. This setting persists for the connection.
Use `--no-install-missing` to turn it off on the next setup run.
Setup looks for existing VASP installations and PAW libraries on the cluster.
Use `--vasp` or `--potcar-root` only to override a choice. VASP needs no
separate license confirmation in the app. VASP and RSPt remain user-supplied programs.
See [setup options and fallback behavior](install.md#command-line).

## Update or remove

Close the app before updating. Projects and settings are stored under
`%USERPROFILE%\.dft-agent`, separately from the installed program. Copy that
folder before trying the beta with an existing workspace.

Uninstall DFT Agent through **Settings → Apps**. Keep the workspace folder to
retain projects and results. [Storage and connection settings](install.md#files-and-updates).
