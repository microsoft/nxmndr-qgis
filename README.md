# nxmndr-qgis

QGIS plugin for interactive geospatial segmentation using foundation models (SAM, etc.) with local and remote inference support.

## Features

- **Model Browser**: Browse and load segmentation models from HuggingFace, local files, or remote servers
- **Quick Labels**: Interactive labeling tool for rapid annotation using vision models
- **Multiple Inference Backends**: Local CPU/GPU inference or connect to remote `nxmndr` servers
- **SAM Support**: Segment Anything Model integration for point/box prompting

## Requirements

- QGIS 3.22+
- Python 3.9+
- `nxmndr` package (the inference backend)

## Installation

### 1. Install the nxmndr package

Install the base inference package into your QGIS Python environment:

```bash
# Find your QGIS Python path:
# Linux: /usr/bin/python3
# Windows: C:\Program Files\QGIS 3.x\apps\Python39\python.exe
# macOS: /Applications/QGIS.app/Contents/MacOS/bin/python3

<qgis-python> -m pip install /path/to/nxmndr/nxmndr/
```

### 2. Install the plugin

Copy the plugin source files to your QGIS plugins directory:

```bash
# Linux/macOS
cp -r src/* ~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/nxmndr_qgis/

# Windows
xcopy /E src\* %APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\nxmndr_qgis\
```

### 3. Enable in QGIS

1. Open QGIS
2. Go to Plugins → Manage and Install Plugins → Installed
3. Enable "Anaximander" (nxmndr-qgis)

## Usage

After installation, a **Models** menu appears in the QGIS menu bar:

- **Models → Browse models**: Open the model browser panel
- **Models → Quick Labels**: Open the quick labeling tool
- **Models → Settings...**: Configure inference providers, authentication, and preferences

### Connecting to a Remote Server

1. Start an `nxmndr` server (see [nxmndr README](https://github.com/microsoft/nxmndr))
2. In QGIS: Models → Settings... → "Inference Providers" tab
3. Add the server URL (e.g., `http://localhost:8080`)

## Development

### Running Tests

Tests require QGIS headless mode dependencies:

```bash
# Ubuntu
sudo apt-get install -y qgis python3-qgis xvfb

# Run tests
pytest -q
```

### Project Structure

```
nxmndr-qgis/
├── pyproject.toml
├── requirements.txt
├── metadata.txt          # QGIS plugin metadata
└── src/
    ├── __init__.py       # Plugin entry point (classFactory)
    ├── ui.py             # Main plugin UI
    ├── controller.py     # Workflow orchestration
    ├── inference/        # Inference integration
    ├── widgets/          # Qt widgets
    └── ...
```

## License

MIT License - see [LICENSE](./LICENSE) for details.
