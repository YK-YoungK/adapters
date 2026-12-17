"""Host-side, one-call MuSiQue agent for Harbor's generated task instruction."""

import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path

from harbor.agents.base import BaseAgent

import client


class MuSiQueOneCall(BaseAgent):
    def __init__(self, *args, trace_dir, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_dir = Path(trace_dir)

    @staticmethod
    def name():
        return client.AGENT_NAME

    def version(self):
        return client.VERSION

    async def setup(self, environment):
        # The client runs on the host, with no tools or agent-side installation.
        pass

    async def run(self, instruction, environment, context):
        if self.model_name != os.environ.get("PARITY_MODEL"):
            raise ValueError("Harbor and the parity client have different model IDs.")
        digest = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        # A response can survive an interrupted upload or verifier. The caller
        # allocates this directory separately for every job (including repeats).
        trace = self.trace_dir / f"{digest}.json"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            prediction = await asyncio.to_thread(client.predict, instruction, trace)
        finally:
            if trace.is_file():
                shutil.copyfile(trace, self.logs_dir / "trace.json")

        local_prediction = self.logs_dir / "prediction.json"
        local_prediction.write_text(
            json.dumps(prediction, ensure_ascii=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # Upload as data. The constant shell command never contains model text.
        await environment.upload_file(local_prediction, "/workspace/.prediction.parity.tmp")
        result = await environment.exec(
            command="mv /workspace/.prediction.parity.tmp /workspace/prediction.json"
        )
        if result.return_code:
            raise RuntimeError(f"Could not publish prediction.json (exit {result.return_code})")
        context.metadata = {"prompt_sha256": digest, "trace": "trace.json"}
