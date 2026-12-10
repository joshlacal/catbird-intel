#!/usr/bin/env python3
"""Unit tests for drive_parquet_gateway.py (S3 ListObjectsV2, HEAD, HTTP Range)."""
from __future__ import annotations

import http.server
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import pyarrow as pa
import pyarrow.parquet as pq

from drive_parquet_gateway import GatewayMetrics, VirtualCatalog, make_handler


class DriveParquetGatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="catbird_gw_test_"))
        (self.tmp / "posts").mkdir(parents=True)
        self.pq_path = self.tmp / "posts/posts-shard-0000.parquet"
        tbl = pa.table(
            {
                "did": pa.array([f"did:plc:u{i}" for i in range(500)], type=pa.string()),
                "seq": pa.array(list(range(1, 501)), type=pa.uint64()),
            }
        )
        pq.write_table(tbl, self.pq_path, compression="zstd")
        self.fsize = self.pq_path.stat().st_size

        self.catalog = VirtualCatalog(
            token_provider=None,
            local_mount_prefix="all-extract-20261024",
            local_dir=self.tmp,
        )
        self.metrics = GatewayMetrics()
        self.srv = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.catalog, self.metrics)
        )
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_s3_list_objects_v2(self) -> None:
        url = f"http://127.0.0.1:{self.port}/catbird/?list-type=2&prefix=all-extract-20261024/posts/"
        with self.opener.open(url, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            root = ET.fromstring(resp.read().decode("utf-8"))
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        keys = [el.text for el in root.findall(".//s3:Contents/s3:Key", ns)]
        self.assertEqual(keys, ["all-extract-20261024/posts/posts-shard-0000.parquet"])

    def test_head_and_range_get(self) -> None:
        url = f"http://127.0.0.1:{self.port}/catbird/all-extract-20261024/posts/posts-shard-0000.parquet"
        head_req = urllib.request.Request(url, method="HEAD")
        with self.opener.open(head_req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(int(resp.headers["Content-Length"]), self.fsize)
            self.assertEqual(resp.headers["Accept-Ranges"], "bytes")

        # Read only the last 8 bytes (Parquet magic "PAR1" + footer len)
        rng_req = urllib.request.Request(url, headers={"Range": f"bytes={self.fsize - 8}-{self.fsize - 1}"})
        with self.opener.open(rng_req, timeout=5) as resp:
            self.assertEqual(resp.status, 206)
            data = resp.read()
        self.assertEqual(len(data), 8)
        self.assertTrue(data.endswith(b"PAR1"))

        with self.opener.open(f"http://127.0.0.1:{self.port}/_metrics", timeout=5) as resp:
            m = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(m["heads"], 1)
        self.assertEqual(m["range_gets"], 1)
        self.assertEqual(m["full_gets"], 0)
        self.assertEqual(m["bytes_served"], 8)

    def test_read_only_rejects_put_and_delete(self) -> None:
        url = f"http://127.0.0.1:{self.port}/catbird/all-extract-20261024/posts/posts-shard-0000.parquet"
        for method in ("PUT", "DELETE", "POST"):
            req = urllib.request.Request(url, method=method)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.opener.open(req, timeout=5)
            self.assertEqual(ctx.exception.code, 501)


if __name__ == "__main__":
    unittest.main()
