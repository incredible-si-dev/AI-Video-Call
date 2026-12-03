import dataclasses
import json

import numpy as np
import pytest

from avatar_service.backend import FakeBackend
from avatar_service.reference import (AvatarReferenceError, Reference, cycle_base_index, letterbox, prepare_reference,
                                      read_video, reference_version)
from conftest import OUT_H, OUT_W, SRC_FRAMES, make_video


def prepare(settings, backend=None, progress=None):
    return prepare_reference(settings, backend or FakeBackend(), progress or (lambda p: None))


def test_cycle_base_index_is_ping_pong():
    assert [cycle_base_index(c, 3) for c in range(6)] == [0, 1, 2, 2, 1, 0]
    assert cycle_base_index(6, 3) == 0 and cycle_base_index(-1, 3) == 0


def test_letterbox_keeps_aspect_ratio():
    img = np.full((120, 160, 3), 200, np.uint8)
    out = letterbox(img, 192, 108)
    assert out.shape == (108, 192, 3)
    assert out[:, :10].max() == 0 and out[:, -10:].max() == 0  # pillar bars
    assert out[54, 96].min() > 150


def test_read_video_resamples_to_25_fps_and_limits_duration(tmp_path):
    p50 = make_video(tmp_path / "v50.avi", fps=50, frames=100)  # 2 s
    assert len(read_video(p50, 10, OUT_W, OUT_H)) == 50
    assert len(read_video(p50, 1, OUT_W, OUT_H)) == 25
    p10 = make_video(tmp_path / "v10.avi", fps=10, frames=20)  # 2 s
    assert len(read_video(p10, 10, OUT_W, OUT_H)) == 50
    frames = read_video(p10, 10, OUT_W, OUT_H)
    assert frames[0].shape == (OUT_H, OUT_W, 3)


def test_missing_and_unreadable_video(settings, tmp_path):
    with pytest.raises(AvatarReferenceError, match="not found"):
        prepare(dataclasses.replace(settings, reference=str(tmp_path / "none.mp4")))
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(AvatarReferenceError):
        prepare(dataclasses.replace(settings, reference=str(bad)))


def test_prepare_builds_cycle_and_reports_progress(settings):
    seen = []
    ref = prepare(settings, progress=seen.append)
    assert isinstance(ref, Reference) and ref.base_count == SRC_FRAMES and ref.frames == 2 * SRC_FRAMES
    assert len(ref.version) == 16
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    assert ref.jpeg(0) == ref.jpeg(ref.frames - 1) and ref.box(2) == ref.box(ref.frames - 3)


def test_cache_is_keyed_by_video_and_settings(settings, tmp_path):
    ref = prepare(settings)
    cache = tmp_path / "cache"
    assert (cache / ref.version / "meta.json").is_file()
    assert json.loads((cache / ref.version / "meta.json").read_text())["base_frames"] == SRC_FRAMES
    assert not list(cache.glob("*.partial"))

    class Spy(FakeBackend):
        calls = 0

        def prepare(self, frames, progress, state_dir):
            Spy.calls += 1
            return super().prepare(frames, progress, state_dir)

    # a cache hit loads the stored frames and boxes (the backend is still asked to prepare from them)
    again = prepare(settings, Spy())
    assert again.version == ref.version and again.base_jpegs == ref.base_jpegs and again.base_boxes == ref.base_boxes

    # another resolution or max_seconds is another version; so is another video
    other = dataclasses.replace(settings, width=OUT_W + 8)
    assert prepare(other).version != ref.version
    assert prepare(dataclasses.replace(settings, max_seconds=0.2)).version != ref.version
    video2 = make_video(tmp_path / "other.avi", frames=SRC_FRAMES + 3)
    assert prepare(dataclasses.replace(settings, reference=str(video2))).version != ref.version
    assert reference_version("a" * 64, settings, "x") != reference_version("a" * 64, settings, "y")


def test_corrupt_cache_entry_is_rebuilt(settings, tmp_path):
    ref = prepare(settings)
    (tmp_path / "cache" / ref.version / "meta.json").write_text("{broken")
    assert prepare(settings).version == ref.version
    assert json.loads((tmp_path / "cache" / ref.version / "meta.json").read_text())["version"] == ref.version


def test_bad_boxes_from_a_backend_are_rejected(settings):
    class Bad(FakeBackend):
        def prepare(self, frames, progress, state_dir):
            return [(0, 0, 0, 10)] * len(frames)

    with pytest.raises(AvatarReferenceError, match="empty or outside"):
        prepare(settings, Bad())
