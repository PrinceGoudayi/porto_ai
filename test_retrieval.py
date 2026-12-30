import unittest
from pathlib import Path

from retrieval import select_context


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).with_name("data.txt").read_text(encoding="utf-8")
        cls.chunks = [chunk.strip() for chunk in data.split("\n\n") if chunk.strip()]
        cls.embeddings = [[0.0] for _ in cls.chunks]

    @staticmethod
    def similarity(_query, _document):
        return 0.0

    def retrieve(self, question):
        return select_context(
            question,
            self.chunks,
            self.embeddings,
            [0.0],
            self.similarity,
        )

    def test_acronym_query_pins_cidic_chunk_when_semantic_scores_tie(self):
        question = "et CIDIC c quoi?"
        cidic_chunk = next(c for c in self.chunks if "Projet phare CIDIC" in c)
        legacy_selection = sorted(
            zip(self.chunks, self.embeddings),
            key=lambda item: self.similarity([0.0], item[1]),
            reverse=True,
        )[:2]

        self.assertNotIn(cidic_chunk, [chunk for chunk, _ in legacy_selection])
        selected = self.retrieve(question)
        self.assertIn(cidic_chunk, selected)
        self.assertIn("https://cidic.aymartconsulting.com/", selected[0])
        self.assertIn("Astro 7", selected[0])

    def test_full_accented_name_pins_cidic_chunk(self):
        selected = self.retrieve("Pourquoi tu ne me parles pas de Cité des Disciples de Christ ?")

        self.assertIn(next(c for c in self.chunks if "Projet phare CIDIC" in c), selected)

    def test_project_followup_includes_cidic_without_history(self):
        selected = self.retrieve("il a fait quel projet ?")
        cidic_chunk = next(c for c in self.chunks if "Projet phare CIDIC" in c)

        self.assertEqual(selected[0], cidic_chunk)

    def test_unrelated_question_keeps_similarity_order(self):
        selected = self.retrieve("Quel est son parcours ?")

        self.assertEqual(selected, self.chunks[:2])


if __name__ == "__main__":
    unittest.main()
