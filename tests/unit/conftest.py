"""Import the workbench service modules before any test patches a class.

Several modules bind ``TrainingRunService`` and its siblings by name when they are
first imported. When that first import happens inside a test that has patched
``training_runs.TrainingRunService`` (the ``training_page`` fixture does), the
patched class stays bound in those modules for the rest of the session, and later
tests fail with a fixture they never used. The suite's alphabetical order happened
to import them first; a different order exposed it. Importing them here, before any
test runs, makes the order irrelevant.
"""

import src.workbench.gguf_evaluation  # noqa: F401
import src.workbench.iteration_execution  # noqa: F401
import src.workbench.iterations  # noqa: F401
import src.workbench.training_plans  # noqa: F401
import src.workbench.training_recovery  # noqa: F401
