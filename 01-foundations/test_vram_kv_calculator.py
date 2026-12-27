import unittest

from vram_kv_calculator import CARD_PRESETS, MODEL_PRESETS, estimate_memory


class TestVramKvCalculator(unittest.TestCase):
    def test_qwen7b_bf16_fits_single_910b(self) -> None:
        report = estimate_memory(
            model=MODEL_PRESETS["qwen2.5-7b"],
            card=CARD_PRESETS["910b"],
            weight_dtype="bf16",
            kv_dtype="bf16",
            seq_len=4096,
            concurrency=32,
            tp=1,
        )
        self.assertTrue(report.fits)
        self.assertGreater(report.weights_gb_per_card, 13.0)
        self.assertLess(report.weights_gb_per_card, 16.0)
        self.assertGreaterEqual(report.max_safe_concurrency, 32)

    def test_qwen72b_bf16_oom_on_single_910b_but_fits_tp4(self) -> None:
        single = estimate_memory(
            model=MODEL_PRESETS["qwen2.5-72b"],
            card=CARD_PRESETS["910b"],
            weight_dtype="bf16",
            kv_dtype="bf16",
            seq_len=4096,
            concurrency=8,
            tp=1,
        )
        self.assertFalse(single.fits)
        self.assertEqual(single.max_safe_concurrency, 0)

        tp4 = estimate_memory(
            model=MODEL_PRESETS["qwen2.5-72b"],
            card=CARD_PRESETS["910b"],
            weight_dtype="bf16",
            kv_dtype="bf16",
            seq_len=4096,
            concurrency=8,
            tp=4,
        )
        self.assertTrue(tp4.fits)
        self.assertGreaterEqual(tp4.max_safe_concurrency, 8)

    def test_950dt_fp8_beats_910b_bf16_decode_ceiling(self) -> None:
        r_910b = estimate_memory(
            model=MODEL_PRESETS["deepseek-r1-32b"],
            card=CARD_PRESETS["910b"],
            weight_dtype="bf16",
            kv_dtype="bf16",
            seq_len=8192,
            concurrency=4,
            tp=2,
        )
        r_950dt = estimate_memory(
            model=MODEL_PRESETS["deepseek-r1-32b"],
            card=CARD_PRESETS["950dt"],
            weight_dtype="fp8",
            kv_dtype="fp8",
            seq_len=8192,
            concurrency=4,
            tp=1,
        )
        self.assertTrue(r_950dt.fits)
        self.assertGreater(r_950dt.theoretical_decode_tok_s, r_910b.theoretical_decode_tok_s)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            estimate_memory(
                model=MODEL_PRESETS["qwen2.5-7b"],
                card=CARD_PRESETS["910b"],
                weight_dtype="bf16",
                kv_dtype="bf16",
                seq_len=0,
                concurrency=1,
                tp=1,
            )


if __name__ == "__main__":
    unittest.main()
