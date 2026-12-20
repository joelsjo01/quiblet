"""Run a copied grader in isolation, just as a published case would."""

import json
import shutil
import subprocess
import sys


def lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def run_grader(tmp_path, grader, catalog, requests):
    pack = tmp_path / "pack"
    pack.mkdir()
    script = shutil.copyfile(grader.__file__, pack / "grading.py")
    (pack / "inputs.jsonl").write_text(catalog)
    return subprocess.run(
        [sys.executable, "-I", "-S", str(script)],
        cwd=tmp_path,
        input=requests,
        text=True,
        capture_output=True,
    )


def scores_for(tmp_path, grader, catalog, requests):
    result = run_grader(tmp_path, grader, catalog, lines(dict(id=k, answer=v) for k, v in requests))
    result.check_returncode()
    return [json.loads(line) for line in result.stdout.splitlines()]
