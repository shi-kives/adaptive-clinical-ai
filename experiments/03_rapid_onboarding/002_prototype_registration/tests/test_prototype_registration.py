import unittest

import numpy as np
from chromadb import EphemeralClient

from prototype_registration import (
    get_or_create_collections,
    register_selected_support_set,
    remove_registered_class,
)


class PrototypeRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.client = EphemeralClient()
        self.prototypes, self.supports = get_or_create_collections(self.client)
        # EphemeralClient may reuse its in-process system between tests.
        for collection in (self.prototypes, self.supports):
            existing = collection.get(include=[])["ids"]
            if existing:
                collection.delete(ids=existing)

    def test_register_retrieve_reregister_and_remove(self):
        # Small synthetic embeddings allow deterministic validation of the
        # Chroma write/query lifecycle without claiming a PathMNIST result.
        candidate_embeddings = np.array(
            [[0.0, 0.0], [0.2, 0.0], [10.0, 10.0], [10.2, 10.0]], dtype=np.float32
        )
        sample_ids = ["c5-a", "c5-b", "c5-c", "c5-d"]
        class7_vector = [0.0, 10.0]
        self.prototypes.upsert(
            ids=["proto_pathmnist_7"],
            embeddings=[class7_vector],
            documents=["7"],
            metadatas=[{"class": "7", "dataset": "pathmnist", "n_support": 1}],
        )

        selected = {"row_positions": [2, 3], "sample_ids": ["c5-c", "c5-d"]}
        report = register_selected_support_set(
            candidate_embeddings=candidate_embeddings,
            candidate_sample_ids=sample_ids,
            selection_result=selected,
            strategy_name="test_selected_method",
            budget=2,
            class_name="5",
            dataset_tag="pathmnist",
            prototype_collection=self.prototypes,
            support_collection=self.supports,
        )
        expected = candidate_embeddings[[2, 3]].mean(axis=0)
        np.testing.assert_allclose(report["prototype_embedding"], expected, rtol=0, atol=1e-7)
        self.assertEqual(report["selected_sample_ids"], ["c5-c", "c5-d"])

        nearest = self.prototypes.query(query_embeddings=[[10.1, 10.0]], n_results=1)
        self.assertEqual(nearest["ids"][0][0], "proto_pathmnist_5")
        registered_supports = self.supports.get(
            where={"$and": [{"dataset": "pathmnist"}, {"class": "5"}]}, include=[]
        )
        self.assertEqual(len(registered_supports["ids"]), 2)

        # A new budget replaces this class's old support records without
        # deleting the existing class-7 prototype.
        smaller = {"row_positions": [3], "sample_ids": ["c5-d"]}
        second = register_selected_support_set(
            candidate_embeddings=candidate_embeddings,
            candidate_sample_ids=sample_ids,
            selection_result=smaller,
            strategy_name="test_selected_method",
            budget=1,
            class_name="5",
            dataset_tag="pathmnist",
            prototype_collection=self.prototypes,
            support_collection=self.supports,
        )
        self.assertEqual(second["stale_support_records_removed"], 1)
        self.assertEqual(
            len(self.supports.get(where={"$and": [{"dataset": "pathmnist"}, {"class": "5"}]}, include=[])["ids"]),
            1,
        )
        self.assertEqual(self.prototypes.count(), 2)

        removed = remove_registered_class(
            class_name="5",
            dataset_tag="pathmnist",
            prototype_collection=self.prototypes,
            support_collection=self.supports,
        )
        self.assertEqual(removed, {"prototype_records_removed": 1, "support_records_removed": 1})
        self.assertEqual(self.prototypes.get(include=[])["ids"], ["proto_pathmnist_7"])

    def test_rejects_mismatched_selection_ids_before_writing(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            register_selected_support_set(
                candidate_embeddings=np.array([[1.0, 2.0]]),
                candidate_sample_ids=["actual-id"],
                selection_result={"row_positions": [0], "sample_ids": ["wrong-id"]},
                strategy_name="test",
                budget=1,
                class_name="5",
                dataset_tag="pathmnist",
                prototype_collection=self.prototypes,
                support_collection=self.supports,
            )
        self.assertEqual(self.prototypes.count(), 0)
        self.assertEqual(self.supports.count(), 0)


if __name__ == "__main__":
    unittest.main()
