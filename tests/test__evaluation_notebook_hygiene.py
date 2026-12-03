"""Keep local evaluation results out of the committed notebooks.

The executable evaluation workflows remain available for local experiments.
Their outputs can include source text, model responses and local paths.
This check is deliberately limited to the two project-evaluation notebooks;
source-extraction fixtures may need saved notebook outputs.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / "workflows"


class TestEvaluationNotebookHygiene(unittest.TestCase):
    def test_project_evaluations_do_not_store_execution_results(self):
        for name in (
            "KiLin_Code_Project_Evaluation.ipynb",
            "KiLin_Literature_Project_Evaluation.ipynb",
        ):
            notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    with self.subTest(notebook=name, cell=index):
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])


if __name__ == "__main__":
    unittest.main()
