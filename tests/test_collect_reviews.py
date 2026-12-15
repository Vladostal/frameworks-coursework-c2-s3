"""Проверки перед ручной разметкой отзывов."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_data as collector


class CollectionQualityTests(unittest.TestCase):
    def test_duplicate_normalization_ignores_layout_case_and_yo(self):
        """Сверяет тексты с разным регистром и буквой ё."""
        self.assertEqual(
            collector.normalize("Всё  НЕ работает!!!\nОчень плохо."),
            collector.normalize("все не работает очень плохо"),
        )

    def test_text_for_annotation_keeps_negation_punctuation_and_emotion(self):
        """Проверяет сохранение отрицания и знаков в отзыве."""
        text = "  Я совсем НЕ злюсь!\n\nПросто очень расстроилась 😔  "
        self.assertEqual(
            collector.prepare_text(text), "Я совсем НЕ злюсь! Просто очень расстроилась 😔"
        )

    def test_contact_filter_does_not_confuse_app_versions_with_phone_numbers(self):
        """Отличает версии программ от контактных данных."""
        text = "После обновления до версии 26.44.74 приложение совсем не работает."
        self.assertIsNone(collector.rejection_reason(text))
        for contact in [
            "test@example.com",
            "+7 (999) 123-45-67",
            "https://example.com",
            "@some_user",
        ]:
            self.assertEqual(
                collector.rejection_reason(f"{text} Свяжитесь со мной: {contact}"),
                "contact_or_external_link",
            )

    def test_near_duplicates_with_small_additions_are_removed(self):
        """Проверяет поиск копии с короткой припиской."""
        index = collector.NearIndex()
        original = " ".join(f"слово{i}" for i in range(40))
        index.add(original)
        self.assertTrue(index.reason(original + " дополнение"))
        self.assertFalse(
            index.reason("другой совершенно независимый отзыв об ошибке приложения")
        )

    def test_short_english_and_empty_reviews_are_not_accepted(self):
        """Проверяет отсев коротких и иноязычных отзывов."""
        for text in [
            "",
            "Хорошо!",
            "This application is excellent and I absolutely love using it every day.",
        ]:
            self.assertIsNotNone(collector.rejection_reason(text))


if __name__ == "__main__":
    unittest.main()
