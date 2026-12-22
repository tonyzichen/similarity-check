from contextlib import redirect_stderr
import io
import os
import unittest
from unittest.mock import patch

from web.serve import main


class ServeTests(unittest.TestCase):
    def run_server(self, argv, environment):
        with patch.dict(os.environ, environment, clear=True), \
                patch("web.app.create_app") as create_app, patch("uvicorn.run") as run:
            main(argv)
        return create_app.call_args.args[0], create_app.return_value, run

    def test_requested_command_and_token_precedence(self):
        settings, app, run = self.run_server(
            ["--token", "cli-token", "--port", "8001"],
            {"DUPLICATE_API_TOKEN": "env-token", "WEB_CONCURRENCY": "4"},
        )
        self.assertEqual(settings.api_token, "cli-token")
        run.assert_called_once_with(app, host="127.0.0.1", port=8001, workers=1)

    def test_environment_token_and_default_port(self):
        settings, app, run = self.run_server([], {"DUPLICATE_API_TOKEN": "env-token"})
        self.assertEqual(settings.api_token, "env-token")
        run.assert_called_once_with(app, host="127.0.0.1", port=8000, workers=1)

    def test_custom_host(self):
        _, app, run = self.run_server(["--token", "token", "--host", "0.0.0.0"], {})
        run.assert_called_once_with(app, host="0.0.0.0", port=8000, workers=1)

    def test_invalid_configuration_exits_before_startup(self):
        for argv in ([], ["--token", " "], ["--token", "token", "--port", "0"],
                     ["--token", "token", "--port", "65536"], ["--port", "abc"]):
            with self.subTest(argv=argv), patch.dict(os.environ, {}, clear=True), \
                    redirect_stderr(io.StringIO()), patch("uvicorn.run") as run:
                with self.assertRaises(SystemExit) as context:
                    main(argv)
                self.assertEqual(context.exception.code, 2)
                run.assert_not_called()
