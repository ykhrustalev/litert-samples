# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline unit tests for build_lfm3_omni_2b_sm8850.py."""

import argparse
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
LFM = HERE.parent.parent
for path in (
    HERE,
    HERE.parent / "google_tensor_g6",
    LFM / "lfm3_1_7b" / "google_tensor_g6",
    LFM / "lfm3_audio_2b" / "speech",
    LFM / "lfm2_5",
):
  if str(path) not in sys.path:
    sys.path.insert(0, str(path))

import build_lfm3_omni_2b_sm8850 as mod  # pylint: disable=g-import-not-at-top


class BuildLfm3Omni2bSm8850Test(unittest.TestCase):

  def test_stages_and_compile_jobs(self):
    self.assertEqual(
        list(mod.STAGES),
        ["download", "export", "embedder", "speech", "compile", "bundle"],
    )
    self.assertEqual(
        [(j[0], j[3]) for j in mod.COMPILE_JOBS],
        [
            ("model_quantized.tflite", True),
            ("vision_encoder_quantized.tflite", True),
            ("audio_encoder.tflite", False),
        ],
    )
    self.assertEqual(mod.BUNDLE, "LFM3-Omni-2B_Qualcomm_SM8850.litertlm")

  def test_compile_model_compiles_all_three_subgraphs(self):
    with tempfile.TemporaryDirectory() as td:
      work = Path(td)
      ex = work / "export"
      ex.mkdir()
      (ex / "model_quantized.tflite").write_bytes(b"dec")
      (ex / "vision_encoder_quantized.tflite").write_bytes(b"vis")
      (ex / "audio_encoder.tflite").write_bytes(b"aud")
      seen = []

      def fake_compile(src, out, fuse_fc):
        seen.append((src.name, out.name, fuse_fc))
        out.write_bytes(b"compiled")

      args = argparse.Namespace(work=work, export_dir=ex)
      with (
          mock.patch.object(mod, "_compile_sm8850", side_effect=fake_compile),
          mock.patch.object(mod.text, "show"),
      ):
        mod.compile_model(args)

      self.assertEqual(
          seen,
          [
              ("model_quantized.tflite", "model_compiled_SM8850.tflite", True),
              (
                  "vision_encoder_quantized.tflite",
                  "vision_encoder_compiled_SM8850.tflite",
                  True,
              ),
              (
                  "audio_encoder.tflite",
                  "audio_encoder_compiled_SM8850.tflite",
                  False,
              ),
          ],
      )

  def test_bundle_passes_all_seven_subgraphs(self):
    with tempfile.TemporaryDirectory() as td:
      work = Path(td)
      ex = work / "export"
      args = argparse.Namespace(work=work, export_dir=ex)

      fake_proto = types.SimpleNamespace(
          LlmMetadata=types.SimpleNamespace(
              TF_LITE_PREFILL_DECODE="DEC",
              TF_LITE_EMBEDDER="EMB",
              TF_LITE_VISION_ENCODER="VENC",
              TF_LITE_VISION_ADAPTER="VADP",
              TF_LITE_AUDIO_ENCODER_HW="AENC",
              TF_LITE_AUDIO_ADAPTER="AADP",
              TF_LITE_AUX="AUX",
          )
      )
      fake_pkg = types.ModuleType("litert_lm_builder")
      fake_rt = types.ModuleType("litert_lm_builder.runtime")
      fake_proto_pkg = types.ModuleType("litert_lm_builder.runtime.proto")
      fake_proto_pkg.llm_metadata_pb2 = fake_proto

      with (
          mock.patch.dict(
              sys.modules,
              {
                  "litert_lm_builder": fake_pkg,
                  "litert_lm_builder.runtime": fake_rt,
                  "litert_lm_builder.runtime.proto": fake_proto_pkg,
              },
          ),
          mock.patch.object(mod.text, "write_bundle") as wb,
      ):
        mod.bundle(args)

      wb.assert_called_once()
      out_path, export_dir, sections = wb.call_args[0]
      self.assertEqual(out_path, work / mod.BUNDLE)
      self.assertEqual(export_dir, ex)
      self.assertEqual(
          [(p.name, k) for p, k in sections],
          [
              ("model_compiled_SM8850.tflite", "DEC"),
              ("embedder_direct.tflite", "EMB"),
              ("vision_encoder_compiled_SM8850.tflite", "VENC"),
              ("vision_adapter_fp16.tflite", "VADP"),
              ("audio_encoder_compiled_SM8850.tflite", "AENC"),
              ("audio_adapter_fp16.tflite", "AADP"),
              ("auxiliary.tflite", "AUX"),
          ],
      )


if __name__ == "__main__":
  unittest.main()
