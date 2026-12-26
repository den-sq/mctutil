from functools import partial

import numpy as np
import pytest

from mctutil.ng.image_shard import assemble_shard, execute_shard_task

cloudvolume = pytest.importorskip("cloudvolume")
sharding = pytest.importorskip("cloudvolume.datasource.precomputed.sharding")


@pytest.mark.parametrize("index_encoding", ["raw", "gzip"])
@pytest.mark.parametrize("bits", [0, 3])
def test_single_join_matches_cloudvolume_with_sparse_minishards(bits, index_encoding):
	spec = sharding.ShardingSpecification(
		"neuroglancer_uint64_sharded_v1", 0, "identity", bits, 0,
		minishard_index_encoding=index_encoding, data_encoding="gzip",
	)
	chunks = {code: bytes(range(n)) for n, code in enumerate([19, 8, 11, 2 ** 63 + 3, 0], 1)}
	payloads = {
		label: memoryview(cloudvolume.compression.compress(chunk, method="gzip"))
		for label, chunk in chunks.items()
	}
	assert assemble_shard(spec, payloads) == spec.synthesize_shard(chunks)


def test_queued_rechunk_uses_one_assembler_and_preserves_edge(tmp_path, monkeypatch):
	pytest.importorskip("igneous.task_creation")
	from cloudvolume import CloudVolume
	from igneous.tasks.image.image import ImageShardTransferTask
	from taskqueue.queueablefns import totask
	from mctutil.ng import image_shard
	from mctutil.ng.shard import create_shard_tasks

	locks = tmp_path / "locks"
	locks.mkdir()
	monkeypatch.setattr("cloudfiles.cloudfiles.CLOUD_FILES_LOCK_DIR", str(locks))
	source = (tmp_path / "source").as_uri()
	target = (tmp_path / "target").as_uri()
	info = CloudVolume.create_new_info(
		num_channels=1, layer_type="image", data_type="uint16", encoding="raw",
		resolution=[1, 1, 1], voxel_offset=[7, 8, 9], chunk_size=[5, 3, 2], volume_size=[10, 9, 6],
	)
	volume = CloudVolume(source, info=info, compress=False)
	volume.commit_info()
	volume.commit_provenance()
	pixels = np.arange(540, dtype=np.uint16).reshape((10, 9, 6, 1))
	volume[:] = pixels
	tasks = list(create_shard_tasks(source, target, 0, (4, 4, 4), "raw", 4096))
	calls = []

	def record(spec, payloads):
		calls.append(len(payloads))
		return assemble_shard(spec, payloads)

	monkeypatch.setattr(image_shard, "assemble_shard", record)
	for task in tasks:
		execute_shard_task(totask(task))
	assert len(calls) == len(tasks)
	assert sum(calls) == 18
	np.testing.assert_array_equal(CloudVolume(target)[:], pixels)

	translated = totask(partial(
		ImageShardTransferTask, source, target, shape=[4] * 3, offset=[7, 8, 9], translate=[1, 0, 0],
	))
	original = []
	monkeypatch.setattr(type(translated), "execute", lambda self: original.append(self))
	execute_shard_task(translated)
	assert original == [translated]
