"""
Memory: single-file vector layers are read by bbox (nothing kept between requests), building reads are capped,
big reads give memory back, and the live-source cache stays bounded.
"""
import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
from shapely.geometry import box

from backend import live_sources as live
from backend.geodata import vectors as V


@pytest.fixture
def layer_file(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-124, -114.5, 5000), rng.uniform(32.6, 41.9, 5000)
    g = gpd.GeoDataFrame({"n": np.arange(5000)}, geometry=[box(x, y, x + 0.01, y + 0.01) for x, y in zip(xs, ys)],
                         crs=4326)
    p = tmp_path / "test_layer.parquet"
    V._write(p, g)
    real = V.layer
    monkeypatch.setattr(V, "layer", lambda lid: {"path": p, "geom": "polygon"} if lid == "test_layer" else real(lid))
    return p, g


def test_file_has_small_row_groups_in_spatial_order(layer_file):
    p, g = layer_file
    md = pq.ParquetFile(p).metadata
    assert md.num_row_groups == 5 and b"covering" in md.metadata[b"geo"]
    assert V.regroup("test_layer") is False          # already in the current layout: not rewritten


def test_query_reads_by_bbox_and_keeps_nothing(layer_file):
    p, g = layer_file
    V.load.cache_clear()
    for bb in [(-122.5, 37.5, -122.0, 38.0), (-120.0, 35.0, -118.0, 37.0), (-125, 32, -114, 42)]:
        got = V.query("test_layer", bb)
        want = g[g.intersects(box(*bb))]
        assert sorted(got["n"]) == sorted(want["n"])
    assert len(V.query("test_layer", (-125, 32, -114, 42), limit=7)) == 7
    assert V.load.cache_info().currsize == 0          # the server path never loads a whole layer


def test_big_reads_trim_memory(layer_file, monkeypatch):
    calls = []
    monkeypatch.setattr(V, "trim", lambda: calls.append(1))
    V.query("test_layer", (-122.5, 37.5, -122.3, 37.7))       # small: no trim
    assert calls == []
    V.query("test_layer", (-124, 33, -115, 41))               # big: trimmed after
    assert calls == [1]


def test_building_reads_are_capped():
    with pytest.raises(ValueError):
        V.query("buildings", (-122.6, 37.2, -121.6, 38.2))


def test_live_source_cache_stays_bounded(monkeypatch):
    monkeypatch.setattr(live, "CACHE_MAX", 20)
    monkeypatch.setattr(live, "_cache", {})

    @live.cached("test-source", ttl=600)
    def f(i):
        return {"i": i}
    for i in range(200):
        assert f(i) == {"i": i}
    assert len(live._cache) <= 20
    assert f(199) == {"i": 199}                               # the newest are kept
