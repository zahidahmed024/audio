"""Point the app at a throwaway data folder before any app module is imported."""

import os
import tempfile

os.environ["VOICESTUDIO_DATA"] = tempfile.mkdtemp(prefix="voicestudio-test-")
