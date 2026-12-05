import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from KatNet.baseline import recon_cgls


SHAPE = (2, 2, 2)
HISTORY = dict(iterations=1, relative_residual=[0.5], relative_update=[1.0],
               seconds=[0.1], normal_residual=[[1, 0.5]])


def write_checkpoint(directory):
    (directory / recon_cgls.STATE_FILE).write_text(json.dumps(HISTORY), encoding="utf-8")
    np.save(directory / recon_cgls.STATE_VOLUME, np.ones(SHAPE, dtype=np.float32))


def test_restore_checkpoint(tmp_path):
    write_checkpoint(tmp_path)
    volume = torch.zeros(SHAPE)
    assert recon_cgls._restore_checkpoint(tmp_path, volume, rank=0) == HISTORY
    torch.testing.assert_close(volume, torch.ones(SHAPE))


@pytest.mark.parametrize("name", [recon_cgls.STATE_FILE, recon_cgls.STATE_VOLUME])
def test_restore_requires_both_files(tmp_path, name):
    write_checkpoint(tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(RuntimeError, match=rf"Could not resume CGLS.*{name}"):
        recon_cgls._restore_checkpoint(tmp_path, torch.zeros(SHAPE), rank=0)


@pytest.mark.parametrize("history", ["{", "{}", '{"iterations": -1}'])
def test_restore_rejects_invalid_history(tmp_path, history):
    write_checkpoint(tmp_path)
    (tmp_path / recon_cgls.STATE_FILE).write_text(history, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Could not resume CGLS"):
        recon_cgls._restore_checkpoint(tmp_path, torch.zeros(SHAPE), rank=0)


@pytest.mark.parametrize("shape,dtype,message", [
    ((1, 2, 2), np.float32, "has shape"),
    (SHAPE, np.int64, "Expected a float32 array"),
])
def test_restore_rejects_incompatible_volume(tmp_path, shape, dtype, message):
    write_checkpoint(tmp_path)
    np.save(tmp_path / recon_cgls.STATE_VOLUME, np.zeros(shape, dtype=dtype))
    with pytest.raises(RuntimeError, match=message):
        recon_cgls._restore_checkpoint(tmp_path, torch.zeros(SHAPE), rank=0)


def test_run_cgls_does_not_start_solver_without_requested_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(recon_cgls, "solver_grid", lambda _: SimpleNamespace(shape=SHAPE))
    args = recon_cgls.build_parser().parse_args(["--proj-folder", "unused", "--resume"])
    with pytest.raises(RuntimeError, match=rf"Could not resume CGLS.*{recon_cgls.STATE_FILE}"):
        recon_cgls.run_cgls(torch.empty(0), None, None, torch.device("cpu"), args, tmp_path, 0, float("inf"))
    assert not list(tmp_path.iterdir())


def distributed_restore(rank, rendezvous, directory, valid):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        volume = torch.zeros(SHAPE)
        # Only rank 0 can access the checkpoint.
        output_dir = directory if rank == 0 else directory / "not-visible"
        if valid:
            assert recon_cgls._restore_checkpoint(output_dir, volume, rank=rank) == HISTORY
            torch.testing.assert_close(volume, torch.ones(SHAPE))
        else:
            with pytest.raises(RuntimeError, match=rf"Could not resume CGLS.*{recon_cgls.STATE_VOLUME}"):
                recon_cgls._restore_checkpoint(output_dir, volume, rank=rank)
            torch.testing.assert_close(volume, torch.zeros(SHAPE))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("valid", [True, False])
def test_rank_zero_shares_checkpoint_or_error(tmp_path, valid, monkeypatch):
    write_checkpoint(tmp_path)
    if not valid:
        (tmp_path / recon_cgls.STATE_VOLUME).write_bytes(b"not a NumPy array")
    # Spawned interpreters must resolve the inner KatNet package, not the checkout directory.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    mp.spawn(distributed_restore, args=((tmp_path / "rendezvous").as_uri(), tmp_path, valid), nprocs=2)
