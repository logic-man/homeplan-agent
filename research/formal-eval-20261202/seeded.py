import random
import runpy
import sys
import numpy as np

random.seed(20261202)
np.random.seed(20261202)
script, *arguments = sys.argv[1:]
sys.argv = [script, *arguments]
sys.path.insert(0, str(__import__('pathlib').Path(script).resolve().parent))
runpy.run_path(script, run_name="__main__")
