import unittest
from types import SimpleNamespace

from src.models.embedder.mmembed import _patch_pack_image_features_api


class PackImageFeaturesCompatibilityTests(unittest.TestCase):
    def test_binds_required_transformers_argument(self):
        class NewTransformersModel:
            config = SimpleNamespace(vision_feature_select_strategy="default")

            def pack_image_features(
                self,
                image_features,
                image_sizes,
                vision_feature_select_strategy,
                image_newline=None,
            ):
                return vision_feature_select_strategy, image_newline

        model = NewTransformersModel()
        self.assertTrue(_patch_pack_image_features_api(model))
        self.assertEqual(
            model.pack_image_features("features", "sizes", image_newline="newline"),
            ("default", "newline"),
        )

    def test_leaves_older_transformers_signature_unchanged(self):
        class OldTransformersModel:
            config = SimpleNamespace()

            def pack_image_features(
                self, image_features, image_sizes, image_newline=None
            ):
                return image_features, image_sizes, image_newline

        model = OldTransformersModel()
        self.assertFalse(_patch_pack_image_features_api(model))
        self.assertEqual(
            model.pack_image_features("features", "sizes", "newline"),
            ("features", "sizes", "newline"),
        )


if __name__ == "__main__":
    unittest.main()
