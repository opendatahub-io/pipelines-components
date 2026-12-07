# AutoRAG assets generator

The generator is installed by the `kfp-components` wheel. Its public API is:

```python
from kfp_components.components.training.autorag.shared.assets_generator import (
    Notebook,
    build_leaderboard_html,
    generate_notebook_from_template,
    generate_starter_kit,
)
```

Importing this package does not require ai4rag. Generation uses ai4rag's template
registry, vector-store helpers, graph settings, and installed version at call time.
Generated notebooks and applications continue importing and depending on ai4rag.

See [notebooks](docs/notebooks.md), [leaderboards](docs/leaderboard.md), and
[starter kits and gateway setup](docs/starter-kit.md) for operational instructions.
The administrator gateway helper lives at
[`scripts/setup-openshell-gateway.sh`](../../../../../../scripts/setup-openshell-gateway.sh),
outside generated ZIPs. From the parent of a pipelines-components checkout, run:

```bash
bash pipelines-components/scripts/setup-openshell-gateway.sh --help
```

## Coordinated release and rollback

ai4rag 0.26.0 removed `ai4rag.assets_generator`. The AutoRAG training image builds
and installs the relocated generator from the local pipelines-components wheel
with `--no-deps`. Its hashed requirements provide ai4rag 0.27.0, KFP, and
kfp-kubernetes. The optional generator tests use the same ai4rag version.

Publish and select the matching training runtime image when recompiling managed
pipelines. Previously compiled pipelines contain the old import path: retain their
compatible image or recompile them. Record the previous image digest and compiled
pipeline definition before switching. Roll back the image and pipeline definition
together.

## Starter-kit lockfile

The bundled `uv.lock` matches the ai4rag release in the AutoRAG images. Validate
an extracted kit with `uv lock --check` and `uv sync --locked`. The OpenShell
Containerfile exports dependencies from the lockfile.

The shared ADR covers direct model endpoints and the deployment handoff.
[ODH-ADR-0008](https://github.com/LukaszCmielowski/architecture-decision-records/blob/autox_3.7_refresh/architecture-decision-records/autorag/ODH-ADR-0008-openai-compatible-model-support.md)

## Verification

The regular Python 3.11 component suites mock ai4rag. Run the optional generator
tests locally with Python 3.12+ and real ai4rag:

```bash
uv venv --python 3.12 /tmp/autorag-generator-venv
uv pip install --python /tmp/autorag-generator-venv/bin/python \
  -r components/training/autorag/shared/tests/assets_generator/requirements.txt
uv build
uv pip install --python /tmp/autorag-generator-venv/bin/python --no-deps dist/*.whl
cp -R components/training/autorag/shared/tests/assets_generator /tmp/autorag-generator-tests
cd /tmp
/tmp/autorag-generator-venv/bin/python -m pytest /tmp/autorag-generator-tests
```

The tests cover the MaaS and direct notebook and starter-kit contracts, plus the
original leaderboard outputs.

Before accepting a coordinated release, also build the wheel and sdist, test the
installed wheel outside the checkout with read-only resources, and build the training
image and run `pip check`. Cluster gateway provisioning is not a migration test;
use `bash -n` and `--help` only.
