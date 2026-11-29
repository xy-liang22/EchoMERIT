"""Run focused reliability-integrity tests in the recorded environment."""
import argparse
from pathlib import Path
import time
import unittest
from .common import load_paths, write_json, sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--paths',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    cfg=load_paths(a.paths);start=time.perf_counter();source=Path(__file__).resolve().parents[2]
    suite=unittest.defaultTestLoader.discover(str(source/'tests/verge'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    vendor_sources={}
    for rel in ['a2/wp3_vendor/panecho_836c46ef6bc4/src/models.py','a2/wp3_vendor/panecho_836c46ef6bc4/content/tasks.pkl','a2/wp3_vendor/panecho_836c46ef6bc4/LICENSES.md','a2/wp3_vendor/echoprime_6d9c1eee02ec/utils/utils.py','a2/wp3_vendor/echoprime_6d9c1eee02ec/echo_prime/model.py','a2/wp3_vendor/echoprime_6d9c1eee02ec/LICENSE']:
        file=Path(cfg['cache_root'])/rel;vendor_sources[rel]={'sha256':sha256(file),'bytes':file.stat().st_size}
    write_json(Path(a.out)/'metrics.json',{'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'success':result.wasSuccessful(),'wall_seconds':time.perf_counter()-start,'vendor_sources_verified_after_runs':vendor_sources})
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
