"""Selection regressions using unit vectors in place of model downloads."""

import unittest

import numpy as np

from cite_kfs import VideoFeatures, select_frames


class CueEncoder:
    def encode_texts(self, prompts):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(prompts), 1))


def video_with_late_cue(length):
    # As the angle decreases, each successive frame better matches the text vector.
    angles = np.linspace(1.5, 0.1, length, dtype=np.float32)
    embeddings = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    zeros = np.zeros(length, dtype=np.float32)
    return VideoFeatures(embeddings, zeros, zeros, zeros)


class SelectorTests(unittest.TestCase):
    def test_late_evidence_can_exclude_frame_zero(self):
        # Archive expectation was calculated with the original nested Sa2vaNew generator.
        video = video_with_late_cue(16)
        for profile, expected in [("archive", [11, 14, 15]), ("paper", [12, 14, 15])]:
            with self.subTest(profile=profile):
                indices, _ = select_frames(video, "red cube", CueEncoder(), k=3, profile=profile)
                self.assertEqual(indices, expected)

    def test_short_clips_use_each_position_once(self):
        for length in (1, 3):
            video = video_with_late_cue(length)
            for profile in ("archive", "paper"):
                # "the" exercises the uniform fallback after stopword removal.
                for query in ("red cube", "the"):
                    with self.subTest(length=length, profile=profile, query=query):
                        indices, _ = select_frames(video, query, CueEncoder(), k=5, profile=profile)
                        self.assertEqual(indices, list(range(length)))


if __name__ == "__main__":
    unittest.main()
