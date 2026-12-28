"""Run extraction or retrieval experiments."""

import sys

from nir_project.pipeline import main

if __name__ == "__main__":
    if sys.argv[1:2] == ["retrieval"]:
        from nir_project.retrieval.experiment import main as retrieval_main

        del sys.argv[1]
        retrieval_main()
    else:
        main()
