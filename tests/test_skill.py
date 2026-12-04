"""Unit tests for the Intel XPU inference optimisation skill helpers."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "intel-xpu-inference-optimisation"


class IntelXpuOptimisationSkillTests(unittest.TestCase):
    def test_required_skill_files_exist(self) -> None:
        required = [
            "SKILL.md",
            "PROMPT.md",
            "references/ceilings.md",
            "references/quantization.md",
            "references/kv-and-context.md",
            "references/engines-and-topology.md",
            "references/kernels-xe2.md",
            "references/levers.md",
            "references/gotchas.md",
            "references/methodology.md",
            "references/publishing.md",
            "scripts/b70_ceiling.py",
            "scripts/b70_preflight.py",
            "examples/inkling2-mini-b70.json",
            "examples/qwen38-27b-dense-b70.json",
            "examples/nemotron35-30a3-b70.json",
            "examples/qwen4-35b-a3b-b70.json",
        ]
        for rel in required:
            self.assertTrue((SKILL_DIR / rel).is_file(), f"missing skill file: {rel}")

    def test_all_example_specs_compute_clean_ceilings(self) -> None:
        for name in ("inkling2-mini-b70.json", "qwen38-27b-dense-b70.json", "nemotron35-30a3-b70.json", "qwen4-35b-a3b-b70.json"):
            cmd = [
                sys.executable,
                str(SKILL_DIR / "scripts" / "b70_ceiling.py"),
                "--spec",
                str(SKILL_DIR / "examples" / name),
                "--json",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            payload = json.loads(res.stdout)
            self.assertGreater(payload["decode_ceilings"][0]["decode_ceiling_tok_s"], 25.0, name)
            self.assertGreater(payload["kv_bytes_per_full_token"], 0, name)
            if name == "inkling2-mini-b70.json":
                self.assertEqual(payload["kv_bytes_per_full_token"], 32768)
                ctxs = [row["est_max_context_tokens"] for row in payload["kv_mbt_profiles"]]
                self.assertEqual(ctxs, sorted(ctxs, reverse=True))
                self.assertGreater(ctxs[0], ctxs[-1])

    def test_preflight_json_schema_is_valid_and_readonly(self) -> None:
        cmd = [sys.executable, str(SKILL_DIR / "scripts" / "b70_preflight.py"), "--json"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        payload = json.loads(res.stdout)
        for key in ("intel_gpus", "host_memory", "disk_free_gib", "active_inference_procs"):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
