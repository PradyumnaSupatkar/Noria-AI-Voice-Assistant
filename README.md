<p align="center">
  <img src="github-bg.noria.png" alt="Noria" width="600">
</p>

<h1 align="center">Noria</h1>

<p align="center">
  <a href="https://trynoria.com">trynoria.com</a>
</p>

<p align="center">
  <strong>Your computer. Your AI. Your control.</strong>
</p>

<p align="center">
  A local-first, open-source AI voice assistant for Windows.
</p>

<p align="center">
  <a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/releases/latest">
    <img src="https://img.shields.io/github/v/release/PradyumnaSupatkar/Noria-AI-Voice-Assistant?style=flat-square&color=blue" alt="Release">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="License">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  </a>
  <img src="https://img.shields.io/badge/Platform-Windows-0078D4?style=flat-square" alt="Windows">
  <a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/actions/workflows/tests.yml">
    <img src="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/actions/workflows/tests.yml/badge.svg" alt="Tests">
  </a>
  <img src="https://img.shields.io/badge/v0.9.0_tests-1513_passed-2EA44F?style=flat-square" alt="Release validation">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#run-from-source">Installation</a> ·
  <a href="#browser-integration">Browser extension</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#privacy">Privacy</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

## Overview

Noria is an open-source AI assistant designed to bridge the
gap between conversational AI and everyday computer
interaction.

Instead of limiting conversations to a chat window, Noria
can interpret natural-language requests and perform supported
actions across your Windows desktop, applications, files
and browser.

Interact with Noria through typed commands, push-to-talk
or hands-free voice activation using **"Hey Noria"**.

Language model inference and speech processing run locally,
while sensitive operations are governed by confirmation
and safety policies.

External services are used for dependency setup, optional
Wikipedia lookups and requested browser activity.

> **Current release: v0.9.0**
>
> Noria's first official release is available as a source-code
> distribution. The project remains under active development.
> A graphical desktop interface and standalone installer are
> planned for future versions.

[View the latest release](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/releases/latest)

## Features

| Capability | Description |
|---|---|
| Local AI | Conversation and request interpretation through Ollama |
| Voice recognition | On-device speech-to-text using Parakeet or supported Whisper models |
| Speech synthesis | Natural spoken responses through Kokoro |
| Wake-word activation | Hands-free interaction using "Hey Noria" |
| Application control | Launch applications and interact with supported controls |
| Window management | Inspect, switch and resize application windows |
| System control | Check battery, time, volume and brightness |
| File management | Find, create, rename, move, copy and recycle files within permitted locations |
| Text interaction | Dictation and scoped file edits |
| Browser integration | Navigation, searches and supported webpage interactions |
| Local memory | Remember and retrieve information across sessions |
| Knowledge lookup | Optional English Wikipedia integration |
| Safety policies | Confirmation, clarification and refusal mechanisms |

### Example requests

```text
Open Notepad.

What time is it?

Set the volume to 30 percent.

Which applications are currently open?

Search YouTube for Python tutorials.

Tell me about Ada Lovelace.

Remember that I prefer concise answers.
```

Requests depend on the available applications, enabled
features and supported tools. Ambiguous or sensitive
requests may require clarification or confirmation.

## Architecture

Noria combines local inference, speech processing,
request interpretation and controlled tool execution.

```mermaid
flowchart TD
    A[Typed Input] --> D[Request Processing]
    B[Push-to-Talk] --> C[Speech Recognition]
    W[Wake-Word Activation] --> C
    C --> D
    D --> E[Interpretation Layer]
    E --> F[Ollama / Qwen3]
    F --> G{Response or Action}
    G -->|Response| H[Text Response]
    G -->|Action| I[Safety and Confirmation Policies]
    I -->|Allowed| J[Tool Execution]
    I -->|Confirmation Required| K[User Confirmation]
    I -->|Denied| L[Refusal]
    K -->|Approved| J
    J --> H
    L --> H
    H --> M[Optional Kokoro Speech Output]
```

*Conceptual overview of the engine's interaction pipeline.*

### Technology stack

| Component | Technology |
|---|---|
| Engine | Python |
| Language model runtime | Ollama |
| Default chat model | Qwen3 4B Instruct |
| Speech recognition | Parakeet / Whisper |
| Speech synthesis | Kokoro |
| Wake detection | sherpa-onnx |
| Windows audio | sounddevice / PortAudio |
| Browser communication | Chromium Native Messaging |
| Local memory encryption | Windows DPAPI |

## System requirements

### Software

- Windows x64
- CPython 3.12, 64-bit
- Git
- Ollama
- Internet access for initial dependency and model downloads
- A microphone for voice input
- An audio output device for spoken responses

### Reference hardware

Noria has been evaluated on the following configuration:

| Component | Configuration |
|---|---|
| Operating system | Windows 11 x64 |
| Processor | AMD Ryzen 7 4800H |
| GPU | NVIDIA RTX 3050 Laptop GPU |
| GPU memory | 4 GB |
| Installed RAM | 16 GB |

This is a tested configuration rather than a strict minimum
hardware specification.

Parakeet speech recognition runs on the CPU. CPU-only
language model inference can be requested using
`--gpu-layers 0`.

End-to-end CPU-only performance and broader hardware
compatibility have not yet been validated.

### Storage

Approximate installed speech model sizes:

| Component | Size |
|---|---:|
| Parakeet | 671 MB |
| Wake model | 5.5 MB |
| Kokoro | 366 MB |

Additional storage is required for the Ollama language model,
Python dependencies, download caches and temporary extraction
files.

Allow sufficient free space on both the installation drive
and the drive used for temporary files. Installation can
require considerably more space than the final model sizes.

## Run from source

### 1. Install prerequisites

Install the following software:

- [Python 3.12](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)
- [Ollama](https://ollama.com/download/windows)

Start the Ollama Windows application before running Noria.

### 2. Clone the repository

Open PowerShell:

```powershell
git clone https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant.git

cd Noria-AI-Voice-Assistant

git switch --detach v0.9.0
```

This selects the published v0.9.0 release instead of the
latest development changes.

### 3. Install Python dependencies

```powershell
py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install -e ".[desktop]"
```

Verify the installation:

```powershell
.\.venv\Scripts\python.exe -m pip check

.\.venv\Scripts\noria.exe --version
```

### 4. Download the language model

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

If PowerShell cannot locate Ollama, verify that Ollama is
installed and reopen the terminal after installation.

### 5. Start Noria

```powershell
.\.venv\Scripts\noria.exe chat --no-memory --no-lookup
```

Noria is now ready for typed interaction.

The initial command disables persistent memory and Wikipedia
lookups. Remove the corresponding flags if you want to
enable those features.

To exit the interactive session:

```text
/quit
```

### 6. Add the browser extension (optional)

For YouTube control and reading or using web pages in Chrome
or Brave, download `noria-browser-bridge-<version>.zip` from
the [latest release](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/releases/latest)
and follow [Browser integration](#browser-integration).

## Voice modes

Noria supports three interaction modes.

| Mode | Input | Default output |
|---|---|---|
| Chat | Keyboard | Text |
| Voice chat | Push-to-talk | Text |
| Hands-free | Wake word | Speech |

### Push-to-talk

Download the Parakeet speech recognition model:

```powershell
.\.venv\Scripts\noria.exe setup-model --model parakeet --download
```

List available audio devices:

```powershell
.\.venv\Scripts\noria.exe devices
```

Start voice chat:

```powershell
.\.venv\Scripts\noria.exe voice-chat --no-memory --no-lookup
```

### Hands-free mode

Download the wake-word model:

```powershell
.\.venv\Scripts\noria.exe setup-wake --download
```

Download the Kokoro speech synthesis model:

```powershell
.\.venv\Scripts\noria.exe setup-voice --engine kokoro --download
```

Start hands-free interaction:

```powershell
.\.venv\Scripts\noria.exe handsfree --no-memory --no-lookup
```

On Windows, the Phase E capture lease allows one participating Noria process
to use the microphone in the current user session. The lease lasts until that
process exits, including during microphone recovery or pause. Close any older
v0.9.0 CLI before using desktop voice or sharing persistent memory. The old CLI
does not participate in either coordination mechanism. Close the desktop before
running CLI wake recalibration or resetting wake templates.

Run the same setup commands without `--download` to check local files. For Whisper Small, run `noria setup-model --model small --download` and select `--asr whisper --speech-model small`. Examples using the short command `noria` assume the environment is active.
Say **"Hey Noria"** followed by your request.

### Wake-word calibration

Check microphone input levels:

```powershell
.\.venv\Scripts\noria.exe mic-levels
```

Calibrate wake detection:

```powershell
.\.venv\Scripts\noria.exe calibrate-wake
```

Wake-word sensitivity depends on your microphone, voice
and acoustic environment. Recalibration may improve
recognition.

### Additional options

| Option | Purpose |
|---|---|
| `--no-memory` | Disable persistent memory for the session |
| `--no-lookup` | Disable Wikipedia lookups |
| `--speak` | Enable spoken replies in chat or voice-chat |
| `--no-speak` | Disable spoken replies in hands-free mode |
| `--gpu-layers 0` | Request CPU-only chat inference |

Model setup commands can also be run without `--download`
to inspect local model availability.

For Whisper Small, download it using:

```powershell
.\.venv\Scripts\noria.exe setup-model --model small --download
```

Select it with `--asr whisper --speech-model small`.

## Browser integration

Noria includes an optional browser extension that enables
supported webpage interactions using Chromium Native
Messaging.

Supported browsers:

- Google Chrome
- Brave

The extension requires Chromium 121 or newer.

### Get the extension

Either download it or use the copy in a clone:

- **Download:** open the
  [latest release](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/releases/latest),
  download `noria-browser-bridge-<version>.zip` under
  **Assets**, and extract it to a folder you will keep,
  for example `%USERPROFILE%\Noria\noria-browser-bridge`.
  The browser loads the extension from that folder, so
  don't delete or move it afterwards.
- **Clone:** use the `extension` directory inside the
  cloned Noria repository.

Both give the same extension ID, so the setup below is
the same either way. To build the zip yourself, run
`python tools/package_extension.py`; it is written to
`dist\`.

### Chrome setup

Register the native messaging host:

```powershell
.\.venv\Scripts\noria.exe setup-browser --browser chrome
```

1. Open `chrome://extensions`.
2. Enable **Developer mode** (top right).
3. Select **Load unpacked**.
4. Choose the extracted `noria-browser-bridge` folder (the
   one that contains `manifest.json`), or the `extension`
   directory of your clone.
5. Verify that the extension ID shown on its card is
   `kcmoalhlocdallmnhgoedkadigealcjj`, matching the setup
   output.
6. Restart Noria.

To update, extract the new release's zip over the same
folder and select the reload button on the extension's
card.

Check browser connectivity:

```powershell
.\.venv\Scripts\noria.exe setup-browser --browser chrome --check
```

For Brave, replace `chrome` with `brave` and use
`brave://extensions`.

The extension requests access to HTTP and HTTPS webpages
to support browser interactions. Review its
[manifest](extension/manifest.json) before enabling it.

## Safety and control

Noria separates language model interpretation from
permission to execute computer actions.

Proposed actions are evaluated by engine-level policies.
Depending on the operation, Noria can execute it, request
clarification, require confirmation or refuse it.

| Operation | Policy |
|---|---|
| Ordinary permitted actions | May execute directly |
| Ambiguous targets | May require clarification |
| Overwriting an existing file | Confirmation required |
| Clicking a control labelled Send | Confirmation required |
| Recycling a file | Two-stage confirmation |
| Permanent file deletion | Blocked |
| Password-field interaction | Blocked |
| Banking and payment pages | Read-only |

Always inspect the target shown in a confirmation before
approving an operation. Verify file edits directly after
execution.

Noria's safeguards reduce risk but do not guarantee
error-free interpretation or execution.

Read the complete
[confirmation rules](docs/confirmation-rules.md).

## Privacy

Noria follows a local-first architecture.

### Local processing

- Language model inference uses the local Ollama service at
  `127.0.0.1:11434`.
- Supported speech recognition and synthesis run locally.
- Memory and application configuration remain on the PC.
- Persistent memory uses Windows DPAPI encryption associated
  with the current Windows user.

### Network activity

Noria is not entirely network-independent.

Network access can occur when:

- Downloading Python dependencies and models.
- Using optional Wikipedia lookups.
- Performing requested browser searches or navigation.

Wikipedia lookups send filtered search queries over HTTPS.
An optional `NORIA_WIKI_CONTACT` value, if configured, is
included in the request user-agent.

Browser activity is subject to the privacy policies of
the destination websites and search providers.

### Local data

Per-user data is stored under:

```text
%LOCALAPPDATA%\Noria
```

Models and associated caches use the local checkout.
Settings and data may also be migrated from the previous
product directory.

Persistent memory is stored in:

```text
%LOCALAPPDATA%\Noria\memory\memory.bin
```

Inspect remembered information:

```powershell
.\.venv\Scripts\noria.exe memory list
```

Remove a memory entry:

```powershell
.\.venv\Scripts\noria.exe memory forget ID
```

Replace `ID` with the relevant entry identifier.

Wake calibration can retain recordings with permission.
The `--keep` flag explicitly authorizes WAV retention.
Calibration data and browser diagnostics may also persist
locally.

Review diagnostic files before sharing them publicly.

## Benchmarks

Noria is evaluated through automated regression tests
and separate agent-performance benchmarks.

These measure different aspects of the system and should
not be interpreted interchangeably.

### v0.9.0 regression validation

| Metric | Result |
|---|---:|
| Total tests | 1,513 |
| Passed | 1,513 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 0 |

The release candidate completed the Windows regression
suite and standard-user acceptance testing with documented
compatibility exceptions.

A passing regression suite does not imply perfect
natural-language understanding or tool execution.

### Historical agent evaluation

| Configuration | Evaluation suite | Success | Unwanted actions | Wrong refusals |
|---|---|---:|---:|---:|
| Neutral baseline | Frozen | 97.4% | 0 | Unreported |
| Neutral baseline | Regular | 97.1% | 0 | Unreported |
| Default mode | Regular | 96.9% | 0 | 0 |

Reference revisions:

- [Neutral baseline — 2061d64](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/commit/2061d6406217eb3eccdff8a22dc1fd524b8c67d3)
- [Default mode — 5473f2b](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/commit/5473f2b3169deedc9b3d56aea5ca62b8f6e85246)

### Held-out evaluation

The held-out benchmark contained 298 independently written
test cases and was executed twice.

| Configuration | Success rate | Unwanted actions per run |
|---|---:|---:|
| Without interpretation layer | 63.4% | 38 |
| Interpretation only | 67.4% | 27 |
| Default mode | 66.4% | 22 |

Additional default-mode measurements:

| Metric | Result |
|---|---:|
| Median latency | 1.71 seconds |
| Clarification rate | 27.1% |
| Average wrong refusals per run | 11.5 |

The 22 unwanted actions in default mode originated from
10 test cases. Of these events, 15 were associated with
three line-edit cases where the evaluator classified opening
and saving the intended file as unwanted actions.

This scoring limitation does not rule out incorrect edits.

### Evaluation notes

The agent benchmarks represent historical engine snapshots,
not a fresh benchmark of the v0.9.0 release.

Later confirmation-policy and wake-detection changes have
not been evaluated using the same benchmark.

An earlier informal single-speaker wake trial recorded
9 successful activations from 10 attempts and no false
activations during a two-minute observation. This is not
a formal wake-word accuracy benchmark.

[Wake calibration reference](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/commit/c640b97cae6e156e31294f16b8b5f014c9764613)

### Further reading

- [Speech recognition evaluation](benchmarks/asr-v1/report.md)
- [Speech pipeline evaluation](benchmarks/speech-pipeline-v2/report.md)
- [Agent evaluation](benchmarks/agent-v1/report.md)
- [Speech test environment](benchmarks/speech-pipeline-v1/report.md)
- [Hardware and latency measurements](docs/latency-v0.3.1.md)


## Windows audio dependencies

Noria uses `sounddevice 0.5.6`, whose Windows wheel provides
PortAudio.

Keep the `SD_ENABLE_ASIO` environment variable unset,
including when considering setting it to `0`.

The standard non-ASIO audio configuration is used by Noria.
Optional ASIO binary redistribution terms remain unresolved,
and these binaries are not distributed with Noria's source
release.

Windows speech synthesis dependencies also include the
GPL-licensed `piper_phonemize 1.5.9` wheel, which contains
eSpeak NG and pronunciation data.

Noria's source release does not bundle that wheel or its
pronunciation data.

See [third-party licenses](THIRD_PARTY_LICENSES.md) for
dependency and model licensing information.

## Roadmap

| Version | Planned milestone |
|---|---|
| v0.9.0 | Initial source release |
| v0.9.1 | Browser integration improvements |
| v0.9.2 | Application control improvements |
| v0.10.0 | Desktop interface and engine integration |
| v1.0.0 | Standalone Windows installer and packaged experience |

Future development will focus on reliability, broader
compatibility, improved task interpretation and a more
accessible installation experience.

The roadmap is subject to change based on development
progress and testing.

## Contributing

Contributions, feedback and bug reports are welcome.

Areas where contributions can help include:

- Browser integration
- Windows accessibility
- Speech recognition
- Wake-word reliability
- Documentation
- Automated testing
- Performance optimization
- Installation compatibility

When submitting a pull request:

1. Create a separate branch for your changes.
2. Keep changes focused on a clearly defined improvement.
3. Run relevant tests.
4. Describe the change and its limitations.
5. Avoid including personal files, recordings, credentials,
   memory databases or private diagnostic logs.

[Report an issue](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/issues)

## Contributors

Thank you to everyone contributing to Noria's development,
documentation, testing and improvement.

<a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=PradyumnaSupatkar/Noria-AI-Voice-Assistant" alt="Noria contributors">
</a>

[View all contributors](https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/graphs/contributors)

## Acknowledgements

Noria builds upon the work of the open-source community,
including:

- Ollama
- Qwen
- NVIDIA Parakeet
- Whisper
- Kokoro
- sherpa-onnx
- PortAudio
- sounddevice

Each project and dependency retains its respective
license and attribution requirements.

## Security

Please report security vulnerabilities privately rather
than disclosing them in public issues.

See the [Security Policy](SECURITY.md).

## License

Noria's own source code is licensed under the
[Apache License 2.0](LICENSE).

- [Project license](LICENSE)
- [Attribution notices](NOTICE)
- [Third-party licenses](THIRD_PARTY_LICENSES.md)

---

<p align="center">
  <strong>Noria</strong><br>
  Local intelligence. Meaningful interaction.
</p>

<p align="center">
  <a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/releases">Releases</a> ·
  <a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant/issues">Issues</a> ·
  <a href="https://github.com/PradyumnaSupatkar/Noria-AI-Voice-Assistant">GitHub</a>
</p>
