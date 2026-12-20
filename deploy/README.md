# Cloud display

The cloud site runs `ui/app.py`, exactly as the local workbench. There is no separate frontend. `TUNESMITH_DISPLAY_ONLY=1` disables mutations, uploads, model execution and external Agent calls; filters, navigation and existing results remain available. Local launches leave this variable unset for normal operation.

One CPU-only Streamlit container serves `/qlora-dashboard/`. It has no GPU, model weights, API keys or MLflow server. The display starts with the built-in fictional example task. Historical records are not included; the instance does not perform cloud training.
