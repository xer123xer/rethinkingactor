from __future__ import annotations

import io
import json
import os
import shutil
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from rethinking.cli import main


class CliTest(unittest.TestCase):
    @contextmanager
    def _tempdir(self):
        path = Path(os.getcwd()) / f".tmp_cli_{uuid4().hex}"
        path.mkdir(parents=True, exist_ok=False)
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def test_run_all_command_dispatches(self) -> None:
        with self._tempdir() as root:
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"experiment_name": "cli_test", "paths": {}}), encoding="utf-8")
            with (
                patch("rethinking.cli._load_config", return_value=object()) as mocked_load_config,
                patch("rethinking.cli.run_all", return_value={"overall": {"base": {"count": 1}}}) as mocked_run_all,
                redirect_stdout(io.StringIO()) as buffer,
            ):
                main(["run-all", "--config", str(config_path)])
            mocked_load_config.assert_called_once_with(str(config_path))
            mocked_run_all.assert_called_once()
            self.assertIn('"count": 1', buffer.getvalue())

    def test_report_command_dispatches_to_report_from_config(self) -> None:
        with self._tempdir() as root:
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            report_path = root / "report.html"
            with (
                patch("rethinking.cli.report_from_config", return_value=report_path) as mocked_report_from_config,
                redirect_stdout(io.StringIO()) as buffer,
            ):
                main(["report", "--config", str(config_path)])
            mocked_report_from_config.assert_called_once_with(str(config_path))
            self.assertIn(str(report_path), buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
