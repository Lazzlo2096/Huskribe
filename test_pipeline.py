import json
import sys
import unittest

from transcribe import (
    BASE,
    inside_project,
    normalize_words,
    whisper_options,
    write_results,
)

sys.dont_write_bytecode = True


class PipelineTests(unittest.TestCase):
    def test_whisper_context_and_whole_input(self):
        options = whisper_options("ru")
        self.assertTrue(options["condition_on_previous_text"])
        self.assertTrue(options["word_timestamps"])
        self.assertNotIn("clip_timestamps", options)

    def test_times_are_clamped_without_losing_words(self):
        words = normalize_words(
            [
                {"start": -0.1, "end": 1, "text": "Да."},
                {"start": 2, "end": 5, "text": "Хорошо."},
            ],
            3,
        )
        self.assertEqual(
            [(w["start"], w["end"]) for w in words], [(0, 1), (2, 3)]
        )
        self.assertEqual([w["text"] for w in words], ["Да.", "Хорошо."])

    def test_no_voice_model_config_or_code(self):
        config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            set(config), {"python", "whisper_model", "gigaam_models"}
        )
        import transcribe

        self.assertFalse(hasattr(transcribe, "diarize"))
        self.assertFalse(hasattr(transcribe, "label_word"))

    def test_text_and_times_output(self):
        folder = BASE / "test_artifacts"
        folder.mkdir(exist_ok=True)
        words = [
            {"start": 0, "end": 1, "text": "Привет."},
            {"start": 40, "end": 41, "text": "Продолжение."},
        ]
        (folder / "asr_segments.json").write_text(
            json.dumps(words, ensure_ascii=False), encoding="utf-8"
        )
        write_results(folder, words, {"pipeline_version": 4})
        data = json.loads(
            (folder / "transcript.json").read_text(encoding="utf-8")
        )
        self.assertEqual(data["words"], words)
        self.assertNotIn("diarization", data)
        self.assertNotIn("turns", data)
        transcript = (folder / "transcript.txt").read_text(
            encoding="utf-8-sig"
        )
        self.assertEqual(transcript.count("["), 2)
        self.assertIn(
            "[00:00:40.000 – 00:00:41.000]\tПродолжение.", transcript
        )
        self.assertIn("Привет. Продолжение.", data["text"])

    def test_outputs_are_restricted(self):
        with self.assertRaises(ValueError):
            inside_project(BASE.parent / "outside")


if __name__ == "__main__":
    unittest.main()
